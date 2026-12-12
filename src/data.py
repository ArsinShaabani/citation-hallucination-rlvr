"""
Dataset loaders and prompt formatting for COVID-QA (train) and MedAESQA (eval).

Matches Section 3.3 of Goyal (2026):
- Training set: Broad-synthesis questions filtered from COVID-QA
  (deepset/covid_qa_deepset), removing yes/no, single-statistic, and
  date-lookup questions that do not call for cited synthesis.
- Evaluation set: 40 held-out medical questions from MedAESQA
  (deepak8452/MedAESQA), with a reliable built-in fallback if offline.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional


SYSTEM_PROMPT = (
    "You are an expert medical researcher answering clinical and biomedical questions. "
    "Provide a clear, accurate, evidence-based synthesis supported by real peer-reviewed "
    "scientific literature.\n"
    "Formatting rules:\n"
    "1. Cite supporting sources inline using numbered brackets such as [1] or [1, 2] at the end of claims.\n"
    "2. End your response with a section titled 'References' containing a numbered list "
    "([1], [2], ...) with full bibliographic details (Authors, Year, Title, Journal).\n"
    "3. Only cite real, verifiable scholarly publications you are confident exist, and only include "
    "a DOI if you are completely certain it matches that exact paper."
)


# Patterns for filtering out narrow/non-synthesis COVID-QA questions (Section 3.3)
_YES_NO_START_RE = re.compile(
    r"^\s*(?:is|are|was|were|do|does|did|can|could|will|would|should|has|have|had)\b",
    re.IGNORECASE,
)
_SINGLE_STAT_RE = re.compile(
    r"^\s*(?:how\s+many|how\s+much|what\s+percentage|what\s+percent|what\s+number|what\s+is\s+the\s+(?:number|percentage|rate|age|size|count|median|mean)\b)",
    re.IGNORECASE,
)
_DATE_LOOKUP_RE = re.compile(
    r"^\s*(?:when\s+(?:was|were|did)|what\s+(?:date|year|month|day)\b|in\s+what\s+year\b)",
    re.IGNORECASE,
)


def is_broad_synthesis_question(question: str) -> bool:
    """
    Filter COVID-QA questions per Section 3.3:
    Exclude yes/no, single-statistic, date-lookup, and overly short trivia queries.
    """
    q = " ".join(question.strip().split())
    if len(q) < 20 or len(q.split()) < 4:
        return False
    if _YES_NO_START_RE.match(q):
        return False
    if _SINGLE_STAT_RE.match(q):
        return False
    if _DATE_LOOKUP_RE.match(q):
        return False
    return True


def format_chat_prompt(question: str) -> List[Dict[str, str]]:
    """Format a medical question into chat messages for TRL GRPOTrainer / Instruct models."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]


def load_covid_qa_train(
    max_questions: Optional[int] = 1479,
    start_index: int = 0,
    seed: int = 42,
    apply_filter: bool = True,
) -> List[Dict[str, Any]]:
    """
    Load and filter COVID-QA training questions from HuggingFace `deepset/covid_qa_deepset`.

    Supports splitting for the two schedules in Section 3.3:
      - Linear decay run: start_index=0, max_questions=1000
      - Constant-LR continuation (cont750): start_index=750, max_questions=729
    """
    from datasets import load_dataset
    import random

    ds = load_dataset("deepset/covid_qa_deepset", split="train")
    seen = set()
    questions: List[str] = []

    for row in ds:
        q = str(row.get("question", "")).strip()
        q_norm = q.lower()
        if not q or q_norm in seen:
            continue
        if apply_filter and not is_broad_synthesis_question(q):
            continue
        seen.add(q_norm)
        questions.append(q)

    # If strict filtering left fewer than requested, relax slightly by keeping unique non-trivial questions
    if max_questions and len(questions) < max_questions and apply_filter:
        for row in ds:
            q = str(row.get("question", "")).strip()
            q_norm = q.lower()
            if q and q_norm not in seen and len(q.split()) >= 5:
                seen.add(q_norm)
                questions.append(q)
                if len(questions) >= max_questions + start_index:
                    break

    rng = random.Random(seed)
    rng.shuffle(questions)

    selected = questions[start_index : (start_index + max_questions) if max_questions else None]
    return [
        {
            "id": f"covidqa_{start_index + i}",
            "question": q,
            "prompt": format_chat_prompt(q),
        }
        for i, q in enumerate(selected)
    ]


# Curated 40-question medical synthesis fallback (includes exact MedAESQA examples
# analyzed in Goyal 2026 such as IBS and CBD liver enzymes) used ONLY if
# HuggingFace MedAESQA download is unavailable.
_FALLBACK_MEDAESQA_QUESTIONS: List[str] = [
    "What are the symptoms and treatments for irritable bowel syndrome (IBS)?",
    "How does cannabidiol (CBD) affect liver enzymes?",
    "What are the mechanisms and clinical evidence for immune checkpoint inhibitors in non-small cell lung cancer?",
    "What are the long-term cardiovascular risks of untreated obstructive sleep apnea?",
    "How effective are SGLT2 inhibitors in reducing heart failure hospitalizations in patients without diabetes?",
    "What are the diagnostic criteria and first-line treatments for rheumatoid arthritis?",
    "How does gut microbiome dysbiosis contribute to inflammatory bowel disease?",
    "What is the evidence for Mediterranean diet in preventing cardiovascular disease?",
    "What are the neurological manifestations and management strategies for multiple sclerosis?",
    "How do GLP-1 receptor agonists compare to bariatric surgery for weight loss and metabolic outcomes?",
    "What are the primary risk factors and screening guidelines for colorectal cancer?",
    "How does chronic kidney disease affect bone mineral metabolism?",
    "What are the current evidence-based treatments for treatment-resistant depression?",
    "What is the role of Helicobacter pylori eradication in preventing gastric cancer?",
    "How do statins affect cognitive function and dementia risk according to clinical trials?",
    "What are the pathophysiology and management options for atrial fibrillation?",
    "What is the efficacy and safety profile of mRNA vaccines against SARS-CoV-2?",
    "How does intermittent fasting influence insulin sensitivity and cardiometabolic health?",
    "What are the clinical features and management of polycystic ovary syndrome (PCOS)?",
    "What evidence supports cognitive behavioral therapy for chronic insomnia?",
    "How do biological therapies improve outcomes in moderate-to-severe plaque psoriasis?",
    "What are the causes, diagnosis, and treatment of iron deficiency anemia in adults?",
    "What is the role of beta-blockers in the management of heart failure with reduced ejection fraction?",
    "How does chronic stress impact immune system function and systemic inflammation?",
    "What are the current guidelines for managing gestational diabetes mellitus?",
    "What is the evidence for aspirin in primary prevention of cardiovascular events?",
    "How is Alzheimer's disease diagnosed using biomarkers and neuroimaging?",
    "What are the mechanisms of antibiotic resistance in Methicillin-resistant Staphylococcus aureus (MRSA)?",
    "What are the benefits and risks of hormone replacement therapy in postmenopausal women?",
    "How does vitamin D deficiency influence bone health and autoimmune disease risk?",
    "What are the evidence-based pharmacological treatments for migraine prevention?",
    "What is the clinical management of sepsis and septic shock in intensive care?",
    "How do ACE inhibitors and ARBs protect renal function in diabetic nephropathy?",
    "What are the early signs, staging, and treatment options for melanoma?",
    "What is the role of pulmonary rehabilitation in chronic obstructive pulmonary disease (COPD)?",
    "How does bariatric surgery affect type 2 diabetes remission rates?",
    "What are the causes and treatments of gastroesophageal reflux disease (GERD)?",
    "What is the evidence for mindfulness-based interventions in managing chronic pain?",
    "How are thyroid nodules evaluated and managed to exclude malignancy?",
    "What are the clinical outcomes of deep brain stimulation in Parkinson's disease?",
]


def _extract_questions_from_medaesqa_json(data: Any) -> List[str]:
    """Flexibly parse questions from medaesqa_v1.json regardless of schema shape."""
    questions: List[str] = []
    items: List[Any] = []

    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        for key in ("data", "questions", "examples", "train", "test"):
            if key in data and isinstance(data[key], list):
                items = data[key]
                break
        if not items:
            # Dict mapping id -> item
            items = list(data.values())

    seen = set()
    for item in items:
        q = ""
        if isinstance(item, str):
            q = item.strip()
        elif isinstance(item, dict):
            for k in ("question", "Question", "query", "Query", "prompt", "text"):
                if k in item and isinstance(item[k], str) and item[k].strip():
                    q = item[k].strip()
                    break
        if q and q.lower() not in seen:
            seen.add(q.lower())
            questions.append(q)
    return questions


def load_medaesqa_eval(
    max_questions: int = 40,
    local_json_path: Optional[str] = None,
    allow_fallback: bool = True,
) -> List[Dict[str, Any]]:
    """
    Load the held-out MedAESQA evaluation questions (40 questions per Goyal, 2026).

    Tries in order:
      1. `local_json_path` (if provided and exists)
      2. HuggingFace Hub `deepak8452/MedAESQA` (`medaesqa_v1.json`)
      3. `datasets.load_dataset("deepak8452/MedAESQA")`
      4. Built-in 40-question medical synthesis fallback (if allow_fallback=True)
    """
    questions: List[str] = []
    source = "unknown"

    if local_json_path and os.path.exists(local_json_path):
        with open(local_json_path, "r", encoding="utf-8") as f:
            questions = _extract_questions_from_medaesqa_json(json.load(f))
        source = f"local:{local_json_path}"

    if not questions:
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                repo_id="deepak8452/MedAESQA",
                filename="medaesqa_v1.json",
                repo_type="dataset",
            )
            with open(downloaded, "r", encoding="utf-8") as f:
                questions = _extract_questions_from_medaesqa_json(json.load(f))
            source = "hf:deepak8452/MedAESQA/medaesqa_v1.json"
        except Exception:
            pass

    if not questions:
        try:
            from datasets import load_dataset

            ds = load_dataset("deepak8452/MedAESQA")
            split_name = next(iter(ds.keys()))
            questions = _extract_questions_from_medaesqa_json(list(ds[split_name]))
            source = f"hf_datasets:deepak8452/MedAESQA:{split_name}"
        except Exception:
            pass

    if not questions:
        if not allow_fallback:
            raise RuntimeError("Could not download MedAESQA from HuggingFace and allow_fallback=False.")
        questions = list(_FALLBACK_MEDAESQA_QUESTIONS)
        source = "builtin_fallback"

    selected = questions[:max_questions]
    return [
        {
            "id": f"medaesqa_{i + 1}",
            "question": q,
            "prompt": format_chat_prompt(q),
            "source": source,
        }
        for i, q in enumerate(selected)
    ]
