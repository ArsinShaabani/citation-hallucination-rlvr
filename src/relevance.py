"""
Relevance-Aware Citation Scorer — Novel Contribution (+2 Bonus Scientific Paper).

Solves the key limitation identified in Sections 4.6 & 6 of Goyal (2026):
  "The verifier checks citation existence, not relevance: on a niche question
   (how CBD affects liver enzymes) the policy drifts to famous-but-off-topic
   CBD literature on anxiety, epilepsy, and schizophrenia."

For each verified citation i, we compute semantic relevance rel_i in [0, 1]
between:
  - Query context: medical question + specific claiming sentence(s) citing [i]
  - Resolved paper: matched real title + abstract + journal from CrossRef/OpenAlex

Supports:
  1. Dense Embedding Scorer (sentence-transformers, e.g. BAAI/bge-small-en-v1.5
     or pritamdeka/S-PubMedBert-MS-MARCO) with in-memory embedding cache.
  2. Lexical/Concept TF-Overlap Fallback (zero downloads, ideal for unit tests
     and offline sanity checks).
"""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from collections import Counter
from typing import Dict, List, Optional

import numpy as np

from src.verifier import VerificationResult

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")

# Lightweight English + medical filler stop words for the lexical fallback
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "may", "might", "could", "should",
    "would", "into", "about", "between", "through", "during", "before", "after",
    "above", "below", "under", "over", "what", "how", "why", "when", "where",
    "which", "who", "does", "did", "study", "studies", "review", "article",
    "journal", "clinical", "patients", "patient", "results", "effect", "effects",
    "using", "based", "associated", "also", "such", "than", "more", "most",
    "other", "some", "these", "those", "their", "there", "been", "being",
}


def build_paper_text(ver: VerificationResult, max_abstract_chars: int = 800) -> str:
    """Build a compact textual representation of a verified scholarly paper."""
    parts: List[str] = []
    if ver.matched_title:
        parts.append(ver.matched_title.strip())
    if ver.matched_journal:
        parts.append(f"Venue: {ver.matched_journal.strip()}")
    if ver.matched_abstract:
        parts.append(ver.matched_abstract.strip()[:max_abstract_chars])
    return ". ".join(parts)


class BaseRelevanceScorer(ABC):
    """Abstract interface for citation-to-question/claim semantic relevance."""

    @abstractmethod
    def score(
        self,
        question: str,
        claiming_sentences: List[str],
        verification: VerificationResult,
    ) -> float:
        """Return calibrated semantic relevance score in [0.0, 1.0]."""


class LexicalRelevanceScorer(BaseRelevanceScorer):
    """
    Fast, deterministic, zero-download lexical/medical-term relevance scorer.

    Computes cosine similarity over content-word term frequencies between
    (question, claiming_sentences) and (matched_title + matched_abstract).
    """

    def __init__(
        self,
        question_weight: float = 0.6,
        claim_weight: float = 0.4,
        min_sim: float = 0.05,
        max_sim: float = 0.55,
    ) -> None:
        self.question_weight = question_weight
        self.claim_weight = claim_weight
        self.min_sim = min_sim
        self.max_sim = max_sim

    @staticmethod
    def _tokenize(text: str) -> Counter:
        tokens = [
            tok for tok in _TOKEN_RE.findall(text.lower())
            if tok not in _STOPWORDS
        ]
        return Counter(tokens)

    @staticmethod
    def _cosine(c1: Counter, c2: Counter) -> float:
        if not c1 or not c2:
            return 0.0
        common = set(c1.keys()) & set(c2.keys())
        if not common:
            return 0.0
        dot = sum(c1[k] * c2[k] for k in common)
        norm1 = math.sqrt(sum(v * v for v in c1.values()))
        norm2 = math.sqrt(sum(v * v for v in c2.values()))
        if norm1 == 0.0 or norm2 == 0.0:
            return 0.0
        return dot / (norm1 * norm2)

    def _calibrate(self, raw_cos: float) -> float:
        if self.max_sim <= self.min_sim:
            return float(np.clip(raw_cos, 0.0, 1.0))
        scaled = (raw_cos - self.min_sim) / (self.max_sim - self.min_sim)
        return float(np.clip(scaled, 0.0, 1.0))

    def score(
        self,
        question: str,
        claiming_sentences: List[str],
        verification: VerificationResult,
    ) -> float:
        if not verification.is_valid:
            return 0.0
        paper_text = build_paper_text(verification)
        if not paper_text:
            return 0.0

        paper_vec = self._tokenize(paper_text)
        q_sim = self._cosine(self._tokenize(question), paper_vec)

        if claiming_sentences:
            claim_text = " ".join(claiming_sentences)
            c_sim = self._cosine(self._tokenize(claim_text), paper_vec)
            raw = self.question_weight * q_sim + self.claim_weight * c_sim
        else:
            raw = q_sim

        return self._calibrate(raw)


class EmbeddingRelevanceScorer(BaseRelevanceScorer):
    """
    Dense neural semantic relevance scorer using SentenceTransformers.

    Recommended lightweight models for Colab/Kaggle:
      - "BAAI/bge-small-en-v1.5" (~133MB, very strong & fast)
      - "pritamdeka/S-PubMedBert-MS-MARCO" (biomedical retrieval specialist)
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        device: Optional[str] = None,
        question_weight: float = 0.6,
        claim_weight: float = 0.4,
        min_cos: float = 0.25,
        max_cos: float = 0.75,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.question_weight = question_weight
        self.claim_weight = claim_weight
        self.min_cos = min_cos
        self.max_cos = max_cos
        self._model = SentenceTransformer(model_name, device=device)
        self._emb_cache: Dict[str, np.ndarray] = {}

    def _encode(self, text: str) -> np.ndarray:
        key = text.strip()[:1000]
        if key not in self._emb_cache:
            vec = self._model.encode(
                key,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            self._emb_cache[key] = np.asarray(vec, dtype=np.float32)
        return self._emb_cache[key]

    def _calibrate(self, raw_cos: float) -> float:
        scaled = (raw_cos - self.min_cos) / max(1e-6, (self.max_cos - self.min_cos))
        return float(np.clip(scaled, 0.0, 1.0))

    def score(
        self,
        question: str,
        claiming_sentences: List[str],
        verification: VerificationResult,
    ) -> float:
        if not verification.is_valid:
            return 0.0
        paper_text = build_paper_text(verification)
        if not paper_text:
            return 0.0

        p_emb = self._encode(paper_text)
        q_emb = self._encode(question)
        q_cos = float(np.dot(q_emb, p_emb))

        if claiming_sentences:
            c_emb = self._encode(" ".join(claiming_sentences))
            c_cos = float(np.dot(c_emb, p_emb))
            raw_cos = self.question_weight * q_cos + self.claim_weight * c_cos
        else:
            raw_cos = q_cos

        return self._calibrate(raw_cos)


def create_relevance_scorer(
    backend: str = "embedding",
    model_name: str = "BAAI/bge-small-en-v1.5",
    device: Optional[str] = None,
    question_weight: float = 0.6,
    claim_weight: float = 0.4,
    min_cos: float = 0.25,
    max_cos: float = 0.75,
) -> BaseRelevanceScorer:
    """Factory to instantiate either the neural embedding or lexical scorer."""
    if backend == "lexical":
        return LexicalRelevanceScorer(
            question_weight=question_weight,
            claim_weight=claim_weight,
        )
    if backend == "embedding":
        return EmbeddingRelevanceScorer(
            model_name=model_name,
            device=device,
            question_weight=question_weight,
            claim_weight=claim_weight,
            min_cos=min_cos,
            max_cos=max_cos,
        )
    raise ValueError(f"Unknown relevance scorer backend: {backend!r}")
