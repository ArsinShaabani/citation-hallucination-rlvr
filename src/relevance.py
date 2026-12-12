# ماژول محاسبه ارتباط معنایی مرجع (نوآوری پروژه برای رفع مشکل بخش 4.6 مقاله)
# هدف: جلوگیری از ارجاع مدل به مقالات واقعی و مشهور اما نامرتبط با سؤال کاربر

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Optional

import numpy as np

from src.verifier import VerificationResult

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")

# کلمات پرتکرار غیرتخصصی که در شباهت لغوی نادیده گرفته می‌شوند
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "may", "might", "could", "should",
    "would", "into", "about", "between", "through", "during", "before", "after",
    "what", "how", "why", "when", "where", "which", "who", "does", "did",
    "study", "studies", "review", "article", "journal", "clinical", "patients",
    "patient", "results", "effect", "effects", "using", "based", "associated",
    "also", "such", "than", "more", "most", "other", "some", "these", "those",
    "their", "there", "been", "being",
}


def build_paper_text(ver: VerificationResult, max_abstract_chars: int = 800) -> str:
    # ساخت متن خلاصه مقاله واقعی از روی عنوان، نام ژورنال و چکیده بازیابی‌شده
    parts: List[str] = []
    if ver.matched_title:
        parts.append(ver.matched_title.strip())
    if ver.matched_journal:
        parts.append(f"Venue: {ver.matched_journal.strip()}")
    if ver.matched_abstract:
        parts.append(ver.matched_abstract.strip()[:max_abstract_chars])
    return ". ".join(parts)


class BaseRelevanceScorer:
    # رابط مشترک بین امتیازدهنده عصبی (Embedding) و امتیازدهنده سبک لغوی
    def score(
        self,
        question: str,
        claiming_sentences: List[str],
        verification: VerificationResult,
    ) -> float:
        raise NotImplementedError


class LexicalRelevanceScorer(BaseRelevanceScorer):
    # امتیازدهنده سبک مبتنی بر شباهت کسینوسی واژگان تخصصی (مناسب برای تست سریع و آفلاین)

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
        return Counter(t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS)

    @staticmethod
    def _cosine(c1: Counter, c2: Counter) -> float:
        if not c1 or not c2:
            return 0.0
        common = set(c1) & set(c2)
        if not common:
            return 0.0
        dot = sum(c1[k] * c2[k] for k in common)
        n1 = math.sqrt(sum(v * v for v in c1.values()))
        n2 = math.sqrt(sum(v * v for v in c2.values()))
        return dot / (n1 * n2) if n1 > 0 and n2 > 0 else 0.0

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
            c_sim = self._cosine(self._tokenize(" ".join(claiming_sentences)), paper_vec)
            raw = self.question_weight * q_sim + self.claim_weight * c_sim
        else:
            raw = q_sim

        # نگاشت خطی به بازه [0, 1]
        scaled = (raw - self.min_sim) / max(1e-6, self.max_sim - self.min_sim)
        return float(np.clip(scaled, 0.0, 1.0))


class EmbeddingRelevanceScorer(BaseRelevanceScorer):
    # امتیازدهنده عصبی با SentenceTransformers (مثل BAAI/bge-small-en-v1.5)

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
        self._cache: Dict[str, np.ndarray] = {}

    def _encode(self, text: str) -> np.ndarray:
        # کش کردن بردارهای Embedding برای جلوگیری از محاسبه تکراری در آموزش GRPO
        key = text.strip()[:1000]
        if key not in self._cache:
            vec = self._model.encode(key, normalize_embeddings=True, show_progress_bar=False)
            self._cache[key] = np.asarray(vec, dtype=np.float32)
        return self._cache[key]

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

        # ترکیب شباهت با کل سؤال (وزن 0.6) و جمله‌ای که این رفرنس را صدا زده (وزن 0.4)
        p_emb = self._encode(paper_text)
        q_cos = float(np.dot(self._encode(question), p_emb))
        if claiming_sentences:
            c_cos = float(np.dot(self._encode(" ".join(claiming_sentences)), p_emb))
            raw_cos = self.question_weight * q_cos + self.claim_weight * c_cos
        else:
            raw_cos = q_cos

        scaled = (raw_cos - self.min_cos) / max(1e-6, self.max_cos - self.min_cos)
        return float(np.clip(scaled, 0.0, 1.0))


class CrossEncoderRelevanceScorer(BaseRelevanceScorer):
    # امتیازدهنده دقیق Cross-Encoder (جلوگیری از خطای هم‌پوشانی صرف نام دارو در Bi-Encoder)

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: Optional[str] = None,
        question_weight: float = 0.6,
        claim_weight: float = 0.4,
    ) -> None:
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.question_weight = question_weight
        self.claim_weight = claim_weight
        self._model = CrossEncoder(model_name, device=device)
        self._cache: Dict[tuple[str, str], float] = {}

    def _pair_prob(self, query: str, doc: str) -> float:
        key = (query.strip()[:500], doc.strip()[:900])
        if key not in self._cache:
            logit = float(self._model.predict([key], show_progress_bar=False)[0])
            # تبدیل لاجیت به احتمال کالیبره در بازه (0, 1) با تابع سیگموید
            self._cache[key] = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))
        return self._cache[key]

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

        q_prob = self._pair_prob(question, paper_text)
        if claiming_sentences:
            c_prob = self._pair_prob(" ".join(claiming_sentences), paper_text)
            return float(self.question_weight * q_prob + self.claim_weight * c_prob)
        return float(q_prob)


def create_relevance_scorer(
    backend: str = "cross_encoder",
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    device: Optional[str] = None,
    question_weight: float = 0.6,
    claim_weight: float = 0.4,
    min_cos: float = 0.25,
    max_cos: float = 0.75,
) -> BaseRelevanceScorer:
    # انتخاب نوع امتیازدهنده (Cross-Encoder دقیق، Embedding یا لغوی)
    if backend == "lexical":
        return LexicalRelevanceScorer(question_weight=question_weight, claim_weight=claim_weight)
    if backend == "cross_encoder":
        return CrossEncoderRelevanceScorer(
            model_name=model_name,
            device=device,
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
