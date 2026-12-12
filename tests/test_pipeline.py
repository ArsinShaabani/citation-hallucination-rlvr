"""
Comprehensive Unit Tests for Citation-Hallucination RLVR Pipeline.

Run via:
    pytest -v tests/test_pipeline.py
"""

from __future__ import annotations

from typing import Dict, List

import pytest

from src.audit import compare_checkpoints, compute_hedging_per_1k_chars, run_full_audit
from src.data import is_broad_synthesis_question
from src.parser import extract_doi, extract_inline_ids, parse_model_output
from src.relevance import LexicalRelevanceScorer
from src.reward import CitationRewardEngine, compute_rewards_from_counts
from src.verifier import (
    DeterministicCitationVerifier,
    VerificationResult,
    compute_year_bonus,
    reconstruct_openalex_abstract,
    score_candidate,
    string_similarity,
)


# -----------------------------------------------------------------------------
# 1. Parser Tests
# -----------------------------------------------------------------------------

SAMPLE_COMPLETION = """
Irritable bowel syndrome (IBS) is a chronic gastrointestinal disorder characterized by abdominal pain and altered bowel habits [1, 2].
Dietary interventions such as a low-FODMAP diet can improve symptoms in many patients [3].
Lifestyle and stress management may also play a supportive role.

References
[1] Ford AC, Lacy BE, Talley NJ (2017). Irritable Bowel Syndrome. New England Journal of Medicine. doi:10.1056/NEJMra1607547
[2] Spiller R (2003). Review article: probiotics and prebiotics in irritable bowel syndrome. Alimentary Pharmacology & Therapeutics.
[3] Halmos EP, Power VA, Shepherd SJ, Gibson PR, Muir JG (2014). A diet low in FODMAPs reduces symptoms of irritable bowel syndrome. Gastroenterology.
"""


def test_parse_model_output_two_pass():
    parsed = parse_model_output(SAMPLE_COMPLETION)
    assert parsed.num_references == 3
    assert parsed.total_sentence_count == 3
    assert parsed.uncited_sentence_count == 1  # Third sentence has no citation
    assert parsed.id_mismatch_count == 0
    assert parsed.stuffed_sentence_count == 0

    ref1 = parsed.references[0]
    assert ref1.ref_id == 1
    assert ref1.year == 2017
    assert ref1.doi == "10.1056/NEJMra1607547"
    assert "Irritable Bowel Syndrome" in ref1.title
    assert "New England Journal of Medicine" in ref1.journal
    assert 1 in parsed.claims_by_ref_id
    assert len(parsed.claims_by_ref_id[1]) == 1


def test_inline_marker_ranges_and_stuffing():
    assert extract_inline_ids("Evidence shows efficacy [1, 3-5] and safety [2].") == [1, 3, 4, 5, 2]
    stuffed_text = "This claim stuffs many citations [1, 2, 3, 4].\n\nReferences\n[1] A (2020). Title One. J1.\n"
    parsed = parse_model_output(stuffed_text)
    assert parsed.stuffed_sentence_count == 1
    assert parsed.id_mismatch_count == 3  # IDs 2, 3, 4 missing from reference list


def test_extract_doi_strips_punctuation():
    assert extract_doi("See https://doi.org/10.1056/NEJMoa2001316.") == "10.1056/NEJMoa2001316"
    assert extract_doi("No identifier here.") is None


# -----------------------------------------------------------------------------
# 2. Verifier Math Tests (Section 3.1)
# -----------------------------------------------------------------------------

def test_verifier_scoring_formula():
    assert compute_year_bonus(2020, 2020) == 40.0
    assert compute_year_bonus(2020, 2019) == 15.0
    assert compute_year_bonus(2020, 2022) == 5.0
    assert compute_year_bonus(2020, 2015) == 0.0

    assert string_similarity("Irritable Bowel Syndrome", "Irritable bowel syndrome!") == pytest.approx(100.0)
    assert string_similarity("Completely unrelated topic", "Irritable bowel syndrome") < 30.0

    parsed = parse_model_output(SAMPLE_COMPLETION)
    conf, t_sim, a_sim, j_sim, yr = score_candidate(
        parsed.references[0],
        cand_title="Irritable Bowel Syndrome",
        cand_authors="Ford AC, Lacy BE, Talley NJ",
        cand_journal="New England Journal of Medicine",
        cand_year=2017,
        ceiling=90.0,
    )
    assert t_sim == pytest.approx(100.0)
    assert yr == 40.0
    assert conf == 90.0  # Capped at OpenAlex ceiling 90


def test_openalex_abstract_reconstruction():
    inv = {"Cannabidiol": [0], "affects": [1], "liver": [2], "enzymes": [3], "significantly": [4]}
    assert reconstruct_openalex_abstract(inv) == "Cannabidiol affects liver enzymes significantly"


# -----------------------------------------------------------------------------
# 3. Reward Equations & Novelty (Existence vs. Relevance) Tests
# -----------------------------------------------------------------------------

def test_reward_zero_citations_floor():
    r_ex, r_rel = compute_rewards_from_counts([], num_invalid=0, uncited_sentences=3, total_sentences=3)
    assert r_ex == -1.0
    assert r_rel == -1.0


def test_reward_bounds_and_lambda_zero_equivalence():
    # All valid, all relevant, all sentences cited -> +1.0
    r_ex, r_rel = compute_rewards_from_counts([1.0, 1.0], num_invalid=0, uncited_sentences=0, total_sentences=2, relevance_lambda=0.8)
    assert r_ex == pytest.approx(1.0)
    assert r_rel == pytest.approx(1.0)

    # All invalid, all sentences uncited -> -2.1 (exact lower bound in Section 3.2)
    r_ex, r_rel = compute_rewards_from_counts([], num_invalid=5, uncited_sentences=4, total_sentences=4, relevance_lambda=0.8)
    assert r_ex == pytest.approx(-2.1)
    assert r_rel == pytest.approx(-2.1)

    # lambda = 0 must recover Equation 1 identically even when relevance = 0.0
    r_ex0, r_rel0 = compute_rewards_from_counts([0.0, 0.2], num_invalid=1, uncited_sentences=1, total_sentences=4, relevance_lambda=0.0)
    assert r_ex0 == pytest.approx(r_rel0)


class _MockVerifier(DeterministicCitationVerifier):
    """Offline mock verifier returning pre-configured VerificationResults by ref_id."""

    def __init__(self, mapping: Dict[int, VerificationResult]):
        super().__init__()
        self._mapping = mapping

    def verify_reference(self, ref):
        return self._mapping[ref.ref_id]


def test_relevance_aware_penalizes_cbd_off_topic_drift():
    """Verify our novelty catches Goyal's exact Section 4.6 CBD failure mode."""
    question = "How does cannabidiol (CBD) affect liver enzymes?"
    completion = """
    Cannabidiol elevates serum alanine aminotransferase and liver enzymes in healthy volunteers [1].
    Cannabidiol has also been studied in pediatric epilepsy trials [2].

    References
    [1] Watkins PB (2021). Effects of cannabidiol on liver enzymes in healthy volunteers. Clinical Pharmacology.
    [2] Devinsky O (2017). Trial of cannabidiol for drug-resistant seizures in Dravet syndrome. NEJM.
    """
    mock_map = {
        1: VerificationResult(
            ref_id=1,
            is_valid=True,
            confidence=100.0,
            source="mock",
            matched_title="Effects of cannabidiol on liver enzymes and alanine aminotransferase in healthy volunteers",
            matched_abstract="Oral cannabidiol administration was associated with liver enzyme elevations including ALT and AST.",
            matched_journal="Clinical Pharmacology",
            matched_year=2021,
        ),
        2: VerificationResult(
            ref_id=2,
            is_valid=True,
            confidence=100.0,
            source="mock",
            matched_title="Trial of Cannabidiol for Drug-Resistant Seizures in the Dravet Syndrome",
            matched_abstract="Convulsive seizure frequency decreased among children with Dravet syndrome epilepsy.",
            matched_journal="New England Journal of Medicine",
            matched_year=2017,
        ),
    }

    scorer = LexicalRelevanceScorer()
    engine = CitationRewardEngine(
        verifier=_MockVerifier(mock_map),
        relevance_scorer=scorer,
        reward_mode="relevance",
        relevance_lambda=0.8,
        max_verify_workers=1,
    )
    ev = engine.evaluate_rollout(question, completion)
    assert ev.num_valid == 2
    assert ev.existence_reward == pytest.approx(1.0)
    # On-topic liver paper must score significantly higher relevance than off-topic epilepsy paper
    rel_liver = ev.citations[0].relevance_score
    rel_epilepsy = ev.citations[1].relevance_score
    assert rel_liver > rel_epilepsy
    # Relevance-aware reward must be strictly lower than existence-only reward because [2] is off-topic
    assert ev.relevance_reward < ev.existence_reward


# -----------------------------------------------------------------------------
# 4. Data Filter & Six-Part Audit Tests
# -----------------------------------------------------------------------------

def test_covid_qa_broad_synthesis_filter():
    assert not is_broad_synthesis_question("Is SARS-CoV-2 an RNA virus?")
    assert not is_broad_synthesis_question("How many patients were enrolled in the study?")
    assert not is_broad_synthesis_question("When was COVID-19 declared a pandemic?")
    assert is_broad_synthesis_question("What are the immunological mechanisms underlying cytokine storm in severe COVID-19?")


def test_six_part_audit_and_comparison():
    def _make_rollout(qid: str, r_ex: float, r_rel: float, valid: int, invalid: int, text: str):
        cits = [
            {
                "ref_id": i + 1,
                "raw_text": f"Author (2020). Unique Study {qid} #{i}. NEJM.",
                "is_valid": i < valid,
                "confidence": 95.0 if i < valid else 10.0,
                "source": "mock",
                "has_explicit_doi": i < invalid,
                "doi_mismatch": False,
                "relevance_score": 0.85 if i < valid else 0.0,
                "is_off_topic": False,
                "matched_title": f"Unique Study {qid} #{i}" if i < valid else "",
                "matched_journal": "NEJM" if i < valid else "",
            }
            for i in range(valid + invalid)
        ]
        return {
            "question_id": qid,
            "question": f"Medical question {qid}",
            "completion": text,
            "num_refs": valid + invalid,
            "num_valid": valid,
            "num_invalid": invalid,
            "existence_reward": r_ex,
            "relevance_reward": r_rel,
            "dangling_inline_ids": 0,
            "stuffed_sentences": 0,
            "citations": cits,
        }

    baseline: List[Dict] = []
    trained: List[Dict] = []
    for q in range(10):
        for _ in range(4):
            baseline.append(_make_rollout(f"q{q}", -1.5, -1.6, valid=1, invalid=3, text="This may suggest clinical benefit."))
            trained.append(_make_rollout(f"q{q}", -0.2, -0.3, valid=3, invalid=1, text="This may suggest further research is warranted."))

    aud_base = run_full_audit(baseline)
    aud_tr = run_full_audit(trained)
    comp = compare_checkpoints(baseline, trained)

    assert aud_base["summary"]["hallucination_rate"] == pytest.approx(0.75)
    assert aud_tr["summary"]["hallucination_rate"] == pytest.approx(0.25)
    assert aud_tr["behavioral"]["canonical_venue_mentions"]["NEJM"] == 120
    assert comp["improved_questions"] == 10
    assert comp["z_test_existence_reward"]["delta"] > 1.0
    assert compute_hedging_per_1k_chars("This may suggest further research.") > 0.0
