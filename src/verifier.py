"""
Deterministic Citation Verifier (Section 3.1 & Figure 1 of Goyal, 2026).

Python port of CheckIfExist (Abbonato, 2026) with Goyal's modifications:
1. In-memory (+ optional persistent JSONL) cache keyed on a hash of normalized
   reference fields so citations repeated across G rollouts incur no API calls.
2. DOI fast path via CrossRef REST API: confidence = 100 if resolved title
   clears title similarity threshold (> 70), capped at sub-threshold 50 when
   the DOI resolves to a different paper (mismatch penalty).
3. Concurrent title/author search against CrossRef and OpenAlex (Semantic
   Scholar removed per Goyal's ablation).
4. Title-dominated candidate scoring:
       score = (2*t + a)/3 + yr + 0.3*j
   with CrossRef confidence ceiling 100 and OpenAlex ceiling 90.
5. Also extracts matched real paper metadata (title, abstract, journal, year,
   DOI) to feed our Relevance-Aware RLVR novelty!
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import requests

from src.parser import ParsedReference

try:
    from rapidfuzz.distance import Levenshtein as _rf_lev

    def _normalized_levenshtein(s1: str, s2: str) -> float:
        return float(_rf_lev.normalized_similarity(s1, s2))
except ImportError:
    def _normalized_levenshtein(s1: str, s2: str) -> float:
        """Pure-Python normalized Levenshtein similarity in [0, 1]."""
        if not s1 and not s2:
            return 1.0
        if not s1 or not s2:
            return 0.0
        n, m = len(s1), len(s2)
        prev = list(range(m + 1))
        for i in range(1, n + 1):
            curr = [i] + [0] * m
            c1 = s1[i - 1]
            for j in range(1, m + 1):
                cost = 0 if c1 == s2[j - 1] else 1
                curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
            prev = curr
        dist = prev[m]
        return 1.0 - (dist / max(n, m))


_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace."""
    if not text:
        return ""
    cleaned = _NON_ALNUM_RE.sub(" ", text.lower())
    return " ".join(cleaned.split())


def jaccard_word_overlap(s1: str, s2: str) -> float:
    """Jaccard word-overlap similarity in [0, 1]."""
    w1 = set(normalize_text(s1).split())
    w2 = set(normalize_text(s2).split())
    if not w1 and not w2:
        return 1.0
    if not w1 or not w2:
        return 0.0
    return len(w1 & w2) / len(w1 | w2)


def string_similarity(s1: str, s2: str) -> float:
    """
    Section 3.1 similarity metric in [0, 100]:
    max(normalized Levenshtein, Jaccard word-overlap) * 100.
    """
    n1 = normalize_text(s1)
    n2 = normalize_text(s2)
    if not n1 or not n2:
        return 0.0
    lev = _normalized_levenshtein(n1, n2)
    jac = jaccard_word_overlap(n1, n2)
    return max(lev, jac) * 100.0


def compute_year_bonus(cited_year: Optional[int], cand_year: Optional[int]) -> float:
    """
    Section 3.1 year bonus:
      40 for exact match, 15 within 1 year, 5 within 2 years, 0 otherwise.
    """
    if cited_year is None or cand_year is None:
        return 0.0
    diff = abs(cited_year - cand_year)
    if diff == 0:
        return 40.0
    if diff == 1:
        return 15.0
    if diff == 2:
        return 5.0
    return 0.0


def score_candidate(
    ref: ParsedReference,
    cand_title: str,
    cand_authors: str,
    cand_journal: str,
    cand_year: Optional[int],
    ceiling: float = 100.0,
) -> Tuple[float, float, float, float, float]:
    """
    Compute Section 3.1 title-dominated candidate score:
        score = (2*t + a)/3 + yr + 0.3*j
    Returns (capped_confidence, title_sim, author_sim, journal_sim, year_bonus).
    """
    t = string_similarity(ref.title, cand_title)
    a = string_similarity(ref.authors, cand_authors) if ref.authors and cand_authors else 0.0
    j = string_similarity(ref.journal, cand_journal) if ref.journal and cand_journal else 0.0
    yr = compute_year_bonus(ref.year, cand_year)
    raw_score = (2.0 * t + a) / 3.0 + yr + 0.3 * j
    capped = min(ceiling, max(0.0, raw_score))
    return capped, t, a, j, yr


def reconstruct_openalex_abstract(inverted_index: Optional[Dict[str, List[int]]]) -> str:
    """Reconstruct plain-text abstract from OpenAlex abstract_inverted_index."""
    if not inverted_index or not isinstance(inverted_index, dict):
        return ""
    positions: List[Tuple[int, str]] = []
    for word, idxs in inverted_index.items():
        if isinstance(idxs, list):
            for pos in idxs:
                positions.append((pos, word))
    if not positions:
        return ""
    positions.sort(key=lambda x: x[0])
    return " ".join(word for _, word in positions)


def clean_abstract(raw_abstract: Optional[str]) -> str:
    """Strip JATS XML / HTML tags from CrossRef abstracts."""
    if not raw_abstract:
        return ""
    text = html.unescape(_HTML_TAG_RE.sub(" ", raw_abstract))
    return " ".join(text.split())


@dataclass
class VerificationResult:
    """Verification verdict and resolved scholarly metadata for one reference."""

    ref_id: int
    is_valid: bool
    confidence: float
    source: str  # crossref_doi, crossref_doi_mismatch, crossref_search, openalex_search, not_found, mock
    title_sim: float = 0.0
    author_sim: float = 0.0
    journal_sim: float = 0.0
    year_bonus: float = 0.0
    has_explicit_doi: bool = False
    doi_mismatch: bool = False
    # Resolved scholarly metadata (used by Relevance-Aware RLVR & Behavioral Audit)
    matched_title: str = ""
    matched_abstract: str = ""
    matched_authors: str = ""
    matched_journal: str = ""
    matched_year: Optional[int] = None
    matched_doi: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DeterministicCitationVerifier:
    """
    Cached, DOI-first citation verifier against CrossRef and OpenAlex.

    Thread-safe for concurrent rollout verification during GRPO training.
    """

    CROSSREF_API = "https://api.crossref.org/works"
    OPENALEX_API = "https://api.openalex.org/works"

    def __init__(
        self,
        mailto: str = "researcher@university.edu",
        cache_path: Optional[str] = None,
        title_threshold: float = 70.0,
        confidence_threshold: float = 70.0,
        doi_mismatch_cap: float = 50.0,
        crossref_ceiling: float = 100.0,
        openalex_ceiling: float = 90.0,
        timeout_seconds: float = 12.0,
        max_retries: int = 2,
        search_rows: int = 5,
    ) -> None:
        self.mailto = mailto
        self.cache_path = cache_path
        self.title_threshold = title_threshold
        self.confidence_threshold = confidence_threshold
        self.doi_mismatch_cap = doi_mismatch_cap
        self.crossref_ceiling = crossref_ceiling
        self.openalex_ceiling = openalex_ceiling
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.search_rows = search_rows

        self._cache: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._session = requests.Session()
        self._session.headers.update(
            {
                "User-Agent": f"CitationHallucinationRLVR/1.0 (mailto:{mailto})",
                "Accept": "application/json",
            }
        )
        # Telemetry counters
        self.cache_hits = 0
        self.api_calls = 0

        if self.cache_path and os.path.exists(self.cache_path):
            self._load_disk_cache()

    def _cache_key(self, ref: ParsedReference) -> str:
        payload = "|".join(
            [
                normalize_text(ref.doi or ""),
                normalize_text(ref.title),
                normalize_text(ref.authors),
                str(ref.year or ""),
                normalize_text(ref.journal),
            ]
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _load_disk_cache(self) -> None:
        try:
            with open(self.cache_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    self._cache[record["key"]] = record["result"]
        except Exception:
            pass

    def _save_to_disk_cache(self, key: str, result_dict: Dict[str, Any]) -> None:
        if not self.cache_path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.cache_path)), exist_ok=True)
        with open(self.cache_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "result": result_dict}, ensure_ascii=False) + "\n")

    def _http_get_json(self, url: str, params: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        for attempt in range(self.max_retries + 1):
            try:
                with self._lock:
                    self.api_calls += 1
                resp = self._session.get(url, params=params, timeout=self.timeout_seconds)
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code == 404:
                    return None
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(0.6 * (2 ** attempt))
                    continue
                return None
            except requests.RequestException:
                if attempt < self.max_retries:
                    time.sleep(0.5 * (2 ** attempt))
                else:
                    return None
        return None

    @staticmethod
    def _extract_crossref_item(item: Dict[str, Any]) -> Dict[str, Any]:
        titles = item.get("title") or []
        title = titles[0] if titles else ""
        journals = item.get("container-title") or []
        journal = journals[0] if journals else ""
        author_list = item.get("author") or []
        authors = ", ".join(
            " ".join(filter(None, [a.get("given", ""), a.get("family", "")])).strip()
            for a in author_list[:8]
        )
        year = None
        for date_field in ("published-print", "published-online", "issued", "created"):
            parts = (item.get(date_field) or {}).get("date-parts")
            if parts and parts[0] and parts[0][0]:
                year = int(parts[0][0])
                break
        abstract = clean_abstract(item.get("abstract"))
        doi = item.get("DOI") or ""
        return {
            "title": title,
            "authors": authors,
            "journal": journal,
            "year": year,
            "abstract": abstract,
            "doi": doi,
        }

    @staticmethod
    def _extract_openalex_item(item: Dict[str, Any]) -> Dict[str, Any]:
        title = item.get("display_name") or item.get("title") or ""
        primary_loc = item.get("primary_location") or {}
        source = primary_loc.get("source") or {}
        journal = source.get("display_name") or ""
        authorships = item.get("authorships") or []
        authors = ", ".join(
            (a.get("author") or {}).get("display_name", "")
            for a in authorships[:8]
        ).strip(", ")
        year = item.get("publication_year")
        abstract = reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
        doi = (item.get("doi") or "").replace("https://doi.org/", "")
        return {
            "title": title,
            "authors": authors,
            "journal": journal,
            "year": int(year) if year else None,
            "abstract": abstract,
            "doi": doi,
        }

    def _lookup_crossref_doi(self, ref: ParsedReference) -> Optional[VerificationResult]:
        if not ref.doi:
            return None
        url = f"{self.CROSSREF_API}/{quote(ref.doi, safe='')}"
        data = self._http_get_json(url, params={"mailto": self.mailto})
        if not data or "message" not in data:
            return None

        meta = self._extract_crossref_item(data["message"])
        t_sim = string_similarity(ref.title, meta["title"])
        a_sim = string_similarity(ref.authors, meta["authors"])
        j_sim = string_similarity(ref.journal, meta["journal"])
        yr_bonus = compute_year_bonus(ref.year, meta["year"])

        # Section 3.1 DOI fast path rule:
        # Confidence 100 when resolved title matches; capped at 50 (invalid) when it does not.
        if t_sim > self.title_threshold:
            # If CrossRef had no abstract, optionally enrich abstract from OpenAlex by DOI
            abstract = meta["abstract"]
            if not abstract and meta["doi"]:
                oa_data = self._http_get_json(
                    self.OPENALEX_API,
                    params={
                        "filter": f"doi:https://doi.org/{meta['doi']}",
                        "per-page": 1,
                        "mailto": self.mailto,
                    },
                )
                oa_results = (oa_data or {}).get("results") or []
                if oa_results:
                    abstract = reconstruct_openalex_abstract(oa_results[0].get("abstract_inverted_index"))
            return VerificationResult(
                ref_id=ref.ref_id,
                is_valid=True,
                confidence=100.0,
                source="crossref_doi",
                title_sim=t_sim,
                author_sim=a_sim,
                journal_sim=j_sim,
                year_bonus=yr_bonus,
                has_explicit_doi=True,
                doi_mismatch=False,
                matched_title=meta["title"],
                matched_abstract=abstract,
                matched_authors=meta["authors"],
                matched_journal=meta["journal"],
                matched_year=meta["year"],
                matched_doi=meta["doi"] or ref.doi,
            )

        # DOI resolved to a DIFFERENT paper -> mismatch! Capped at sub-threshold 50.
        return VerificationResult(
            ref_id=ref.ref_id,
            is_valid=False,
            confidence=self.doi_mismatch_cap,
            source="crossref_doi_mismatch",
            title_sim=t_sim,
            author_sim=a_sim,
            journal_sim=j_sim,
            year_bonus=yr_bonus,
            has_explicit_doi=True,
            doi_mismatch=True,
            matched_title=meta["title"],
            matched_abstract=meta["abstract"],
            matched_authors=meta["authors"],
            matched_journal=meta["journal"],
            matched_year=meta["year"],
            matched_doi=meta["doi"] or ref.doi,
        )

    def _search_crossref(self, ref: ParsedReference) -> List[Tuple[str, float, Dict[str, Any]]]:
        query = " ".join(filter(None, [ref.title, ref.authors[:80]])).strip()
        if not query:
            return []
        data = self._http_get_json(
            self.CROSSREF_API,
            params={
                "query.bibliographic": query[:300],
                "rows": self.search_rows,
                "mailto": self.mailto,
            },
        )
        items = ((data or {}).get("message") or {}).get("items") or []
        return [("crossref_search", self.crossref_ceiling, self._extract_crossref_item(it)) for it in items]

    def _search_openalex(self, ref: ParsedReference) -> List[Tuple[str, float, Dict[str, Any]]]:
        query = ref.title.strip() or ref.raw_text[:200]
        if not query:
            return []
        data = self._http_get_json(
            self.OPENALEX_API,
            params={
                "search": query[:300],
                "per-page": self.search_rows,
                "mailto": self.mailto,
            },
        )
        items = (data or {}).get("results") or []
        return [("openalex_search", self.openalex_ceiling, self._extract_openalex_item(it)) for it in items]

    def verify_reference(self, ref: ParsedReference) -> VerificationResult:
        """
        Verify a single ParsedReference via the cached, DOI-first pipeline
        (Figure 1 of Goyal, 2026).
        """
        key = self._cache_key(ref)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self.cache_hits += 1
                res = VerificationResult(**cached)
                res.ref_id = ref.ref_id
                return res

        # Step 1: DOI fast path
        if ref.doi:
            doi_result = self._lookup_crossref_doi(ref)
            if doi_result is not None:
                with self._lock:
                    self._cache[key] = doi_result.to_dict()
                    self._save_to_disk_cache(key, doi_result.to_dict())
                return doi_result
            # If DOI did not resolve (404/fail), fall through to title/author search per Fig. 1

        # Step 2: Concurrent CrossRef + OpenAlex title/author search
        candidates: List[Tuple[str, float, Dict[str, Any]]] = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_cr = pool.submit(self._search_crossref, ref)
            f_oa = pool.submit(self._search_openalex, ref)
            candidates.extend(f_cr.result())
            candidates.extend(f_oa.result())

        best_res = VerificationResult(
            ref_id=ref.ref_id,
            is_valid=False,
            confidence=0.0,
            source="not_found",
            has_explicit_doi=ref.has_doi,
        )

        # Also keep the best abstract if CrossRef won without an abstract
        best_oa_abstract = ""
        best_oa_title_sim = 0.0

        for source, ceiling, meta in candidates:
            conf, t_sim, a_sim, j_sim, yr_bonus = score_candidate(
                ref,
                cand_title=meta["title"],
                cand_authors=meta["authors"],
                cand_journal=meta["journal"],
                cand_year=meta["year"],
                ceiling=ceiling,
            )
            if source == "openalex_search" and meta["abstract"] and t_sim > best_oa_title_sim:
                best_oa_title_sim = t_sim
                best_oa_abstract = meta["abstract"]

            is_accepted = (t_sim > self.title_threshold) and (conf >= self.confidence_threshold)
            # Prefer accepted candidates, then higher confidence
            better = (is_accepted and not best_res.is_valid) or (
                is_accepted == best_res.is_valid and conf > best_res.confidence
            )
            if better:
                best_res = VerificationResult(
                    ref_id=ref.ref_id,
                    is_valid=is_accepted,
                    confidence=conf,
                    source=source,
                    title_sim=t_sim,
                    author_sim=a_sim,
                    journal_sim=j_sim,
                    year_bonus=yr_bonus,
                    has_explicit_doi=ref.has_doi,
                    doi_mismatch=False,
                    matched_title=meta["title"],
                    matched_abstract=meta["abstract"],
                    matched_authors=meta["authors"],
                    matched_journal=meta["journal"],
                    matched_year=meta["year"],
                    matched_doi=meta["doi"],
                )

        # Enrich abstract from OpenAlex match if CrossRef matched the same paper without an abstract
        if best_res.is_valid and not best_res.matched_abstract and best_oa_abstract and best_oa_title_sim > self.title_threshold:
            best_res.matched_abstract = best_oa_abstract

        with self._lock:
            self._cache[key] = best_res.to_dict()
            self._save_to_disk_cache(key, best_res.to_dict())

        return best_res

    def verify_references(
        self,
        references: List[ParsedReference],
        max_workers: int = 4,
    ) -> List[VerificationResult]:
        """Verify a list of references concurrently while preserving order."""
        if not references:
            return []
        if max_workers <= 1 or len(references) == 1:
            return [self.verify_reference(r) for r in references]
        with ThreadPoolExecutor(max_workers=min(max_workers, len(references))) as pool:
            return list(pool.map(self.verify_reference, references))
