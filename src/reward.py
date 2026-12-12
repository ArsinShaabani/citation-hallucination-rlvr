# محاسبه تابع پاداش یادگیری تقویتی (هم حالت مقاله اصلی و هم حالت حساس به ارتباط معنایی)
# حالت مقاله اصلی (lambda=0):   R = (N_valid - 2*N_invalid)/N - 0.1*(k/|S|)
# حالت پیشنهادی (lambda>0):     هر مرجع معتبر به اندازه (1-lambda) + lambda*rel_i پاداش می‌گیرد

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional

from src.parser import parse_model_output
from src.relevance import BaseRelevanceScorer
from src.verifier import DeterministicCitationVerifier


@dataclass
class CitationScoreDetail:
    # جزئیات بررسی هر رفرنس در یک پاسخ
    ref_id: int
    raw_text: str
    is_valid: bool
    confidence: float
    source: str
    has_explicit_doi: bool
    doi_mismatch: bool
    relevance_score: float
    is_off_topic: bool
    matched_title: str = ""
    matched_journal: str = ""
    matched_year: Optional[int] = None
    matched_doi: str = ""


@dataclass
class RolloutEvaluation:
    # خروجی کامل ارزیابی و پاداش یک پاسخ تولیدشده توسط مدل
    question: str
    completion: str
    num_refs: int
    num_valid: int
    num_invalid: int
    uncited_sentences: int
    total_sentences: int
    existence_reward: float
    relevance_reward: float
    active_reward: float
    reward_mode: str
    relevance_lambda: float
    hallucination_rate: Optional[float]
    mean_valid_relevance: Optional[float]
    off_topic_valid_count: int
    explicit_doi_count: int
    doi_mismatch_count: int
    dangling_inline_ids: int
    stuffed_sentences: int
    citations: List[CitationScoreDetail] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_rewards_from_counts(
    valid_relevances: List[float],
    num_invalid: int,
    uncited_sentences: int,
    total_sentences: int,
    relevance_lambda: float = 0.8,
    invalid_penalty_weight: float = 2.0,
    uncited_sentence_penalty: float = 0.1,
    zero_citation_floor: float = -1.0,
) -> tuple[float, float]:
    # محاسبه همزمان پاداش مقاله اصلی (R_exist) و پاداش پیشنهادی (R_rel) در بازه [-2.1, +1.0]
    n_valid = len(valid_relevances)
    n_total = n_valid + num_invalid

    # اگر مدل هیچ مرجعی ندهد، کف پاداش (-1) اعمال می‌شود تا از طفره‌روی جلوگیری شود
    if n_total == 0:
        return zero_citation_floor, zero_citation_floor

    uncited_term = uncited_sentence_penalty * (
        (uncited_sentences / total_sentences) if total_sentences > 0 else 0.0
    )

    # معادله (1) مقاله اصلی
    r_exist = (n_valid - invalid_penalty_weight * num_invalid) / n_total - uncited_term

    # معادله توسعه‌یافته ما با لحاظ کردن ارتباط معنایی هر مرجع معتبر
    weighted_valid = sum(
        (1.0 - relevance_lambda) + relevance_lambda * max(0.0, min(1.0, rel))
        for rel in valid_relevances
    )
    r_rel = (weighted_valid - invalid_penalty_weight * num_invalid) / n_total - uncited_term
    return float(r_exist), float(r_rel)


class CitationRewardEngine:
    # ترکیب پارسر + اعتبارسنج + امتیازدهنده ارتباط معنایی برای تولید پاداش هر پاسخ

    def __init__(
        self,
        verifier: DeterministicCitationVerifier,
        relevance_scorer: Optional[BaseRelevanceScorer] = None,
        reward_mode: str = "existence",
        relevance_lambda: float = 0.8,
        invalid_penalty_weight: float = 2.0,
        uncited_sentence_penalty: float = 0.1,
        zero_citation_floor: float = -1.0,
        off_topic_threshold: float = 0.30,
        max_verify_workers: int = 4,
    ) -> None:
        if reward_mode not in ("existence", "relevance"):
            raise ValueError(f"Invalid reward_mode: {reward_mode}")
        if reward_mode == "relevance" and relevance_scorer is None:
            raise ValueError("برای حالت relevance باید relevance_scorer تنظیم شود.")

        self.verifier = verifier
        self.relevance_scorer = relevance_scorer
        self.reward_mode = reward_mode
        self.relevance_lambda = relevance_lambda
        self.invalid_penalty_weight = invalid_penalty_weight
        self.uncited_sentence_penalty = uncited_sentence_penalty
        self.zero_citation_floor = zero_citation_floor
        self.off_topic_threshold = off_topic_threshold
        self.max_verify_workers = max_verify_workers

    def evaluate_rollout(self, question: str, completion: str) -> RolloutEvaluation:
        parsed = parse_model_output(completion)
        verifications = self.verifier.verify_references(
            parsed.references, max_workers=self.max_verify_workers
        )

        valid_relevances: List[float] = []
        details: List[CitationScoreDetail] = []
        num_invalid = 0
        off_topic_valid = 0
        explicit_doi = 0
        doi_mismatch = 0

        for ref, ver in zip(parsed.references, verifications):
            if ref.has_doi:
                explicit_doi += 1
            if ver.doi_mismatch:
                doi_mismatch += 1

            rel_score = 0.0
            is_off_topic = False
            if ver.is_valid:
                if self.relevance_scorer is not None:
                    claims = parsed.claims_by_ref_id.get(ref.ref_id, [])
                    rel_score = self.relevance_scorer.score(question, claims, ver)
                else:
                    rel_score = 1.0
                valid_relevances.append(rel_score)
                if self.relevance_scorer is not None and rel_score < self.off_topic_threshold:
                    is_off_topic = True
                    off_topic_valid += 1
            else:
                num_invalid += 1

            details.append(
                CitationScoreDetail(
                    ref_id=ref.ref_id,
                    raw_text=ref.raw_text,
                    is_valid=ver.is_valid,
                    confidence=ver.confidence,
                    source=ver.source,
                    has_explicit_doi=ref.has_doi,
                    doi_mismatch=ver.doi_mismatch,
                    relevance_score=rel_score,
                    is_off_topic=is_off_topic,
                    matched_title=ver.matched_title,
                    matched_journal=ver.matched_journal,
                    matched_year=ver.matched_year,
                    matched_doi=ver.matched_doi,
                )
            )

        r_exist, r_rel = compute_rewards_from_counts(
            valid_relevances=valid_relevances,
            num_invalid=num_invalid,
            uncited_sentences=parsed.uncited_sentence_count,
            total_sentences=parsed.total_sentence_count,
            relevance_lambda=self.relevance_lambda,
            invalid_penalty_weight=self.invalid_penalty_weight,
            uncited_sentence_penalty=self.uncited_sentence_penalty,
            zero_citation_floor=self.zero_citation_floor,
        )

        active = r_exist if self.reward_mode == "existence" else r_rel
        n_total = len(parsed.references)
        return RolloutEvaluation(
            question=question,
            completion=completion,
            num_refs=n_total,
            num_valid=len(valid_relevances),
            num_invalid=num_invalid,
            uncited_sentences=parsed.uncited_sentence_count,
            total_sentences=parsed.total_sentence_count,
            existence_reward=r_exist,
            relevance_reward=r_rel,
            active_reward=active,
            reward_mode=self.reward_mode,
            relevance_lambda=self.relevance_lambda,
            hallucination_rate=(num_invalid / n_total) if n_total > 0 else None,
            mean_valid_relevance=(
                sum(valid_relevances) / len(valid_relevances)
                if (valid_relevances and self.relevance_scorer is not None)
                else None
            ),
            off_topic_valid_count=off_topic_valid,
            explicit_doi_count=explicit_doi,
            doi_mismatch_count=doi_mismatch,
            dangling_inline_ids=parsed.id_mismatch_count,
            stuffed_sentences=parsed.stuffed_sentence_count,
            citations=details,
        )


def _extract_text(item: Any, role_filter: Optional[str] = None) -> str:
    # تبدیل فرمت‌های مختلف ورودی TRL (رشته ساده یا لیست پیام‌های چت) به متن
    if isinstance(item, str):
        return item
    if isinstance(item, list):
        parts = [
            m.get("content", "")
            for m in item
            if isinstance(m, dict)
            and m.get("content")
            and (role_filter is None or m.get("role") == role_filter)
        ]
        if not parts and role_filter is not None:
            return _extract_text(item, role_filter=None)
        return "\n".join(parts)
    if isinstance(item, dict):
        return str(item.get("content", ""))
    return str(item)


def make_trl_reward_func(
    engine: CitationRewardEngine, log_path: Optional[str] = None
) -> Callable[..., List[float]]:
    # ساخت تابع پاداش سازگار با GRPOTrainer کتابخانه TRL همراه با ثبت لاگ هر گام
    step_state = {"step": 0}
    lock = threading.Lock()
    if log_path:
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)

    def citation_reward_func(
        prompts: List[Any],
        completions: List[Any],
        question: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> List[float]:
        t0 = time.time()
        rewards: List[float] = []
        evals: List[RolloutEvaluation] = []

        for i, (p_item, c_item) in enumerate(zip(prompts, completions)):
            q_text = (
                question[i]
                if (question is not None and i < len(question))
                else _extract_text(p_item, role_filter="user")
            )
            ev = engine.evaluate_rollout(q_text, _extract_text(c_item))
            evals.append(ev)
            rewards.append(ev.active_reward)

        if log_path and evals:
            elapsed = time.time() - t0
            with lock:
                step_state["step"] += 1
                n = len(rewards)
                mean_r = sum(rewards) / n
                std_r = (sum((r - mean_r) ** 2 for r in rewards) / n) ** 0.5
                valid_sum = sum(e.num_valid for e in evals)
                invalid_sum = sum(e.num_invalid for e in evals)
                total_refs = valid_sum + invalid_sum
                rel_vals = [e.mean_valid_relevance for e in evals if e.mean_valid_relevance is not None]

                log_row = {
                    "call_step": step_state["step"],
                    "elapsed_sec": round(elapsed, 2),
                    "reward_mode": engine.reward_mode,
                    "mean_active_reward": round(mean_r, 4),
                    "mean_existence_reward": round(sum(e.existence_reward for e in evals) / n, 4),
                    "mean_relevance_reward": round(sum(e.relevance_reward for e in evals) / n, 4),
                    "within_batch_std": round(std_r, 4),
                    "is_degenerate": all(abs(r - rewards[0]) < 1e-6 for r in rewards),
                    "total_refs": total_refs,
                    "valid_refs": valid_sum,
                    "invalid_refs": invalid_sum,
                    "hallucination_rate": round(invalid_sum / total_refs, 4) if total_refs > 0 else None,
                    "mean_valid_relevance": round(sum(rel_vals) / len(rel_vals), 4) if rel_vals else None,
                    "explicit_doi_rate": round(sum(e.explicit_doi_count for e in evals) / total_refs, 4) if total_refs > 0 else None,
                    "cache_hits": engine.verifier.cache_hits,
                    "api_calls": engine.verifier.api_calls,
                }
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(log_row, ensure_ascii=False) + "\n")
        return rewards

    citation_reward_func.__name__ = f"citation_{engine.reward_mode}_reward"
    return citation_reward_func
