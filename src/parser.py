"""
Two-pass reference and inline-citation parser (Section 3.1 of Goyal, 2026).

Pass 1: Numbered reference-list parser keyed on a "References"/"Bibliography"
        header. Extracts reference ID, authors, year, title, journal, and DOI.
Pass 2: Body sentence splitter and inline-marker parser ([1], [1,2], [1-3], ...)
        used to compute uncited-sentence coverage k/|S|, ID mismatch checks,
        cite-stuffing (>=4 cites/sentence), and claim-to-reference mapping for
        Relevance-Aware verification.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple


# Matches markdown or plain-text References / Bibliography headers
_REF_HEADER_RE = re.compile(
    r"(?im)^[\s#*_\-]*\b(?:references|bibliography|works\s+cited|sources)\b[\s:*_\-]*$"
)

# Matches numbered reference entries at the start of a line:
#   [1] ..., 1. ..., 1) ...
_REF_ITEM_START_RE = re.compile(
    r"(?m)^\s*(?:\[(\d{1,3})\]|(\d{1,3})[.)])\s+"
)

# Matches standard DOIs (e.g. 10.1056/NEJMoa2001316)
_DOI_RE = re.compile(
    r"(?:https?://(?:dx\.)?doi\.org/|doi\s*:\s*)?(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)",
    re.IGNORECASE,
)

# Matches 4-digit publication years from 1900 to 2029
_YEAR_RE = re.compile(r"\b(19\d{2}|20[0-2]\d)\b")

# Matches inline bracketed numeric citation groups like [1], [1, 2], [1-3], [1, 3–5]
_INLINE_BRACKET_RE = re.compile(
    r"\[(\s*\d+(?:\s*[-–—]\s*\d+)?(?:\s*[,;]\s*\d+(?:\s*[-–—]\s*\d+)?)*\s*)\]"
)

# Common abbreviations that must not trigger a sentence split
_ABBREV_PATTERNS = [
    r"\bet\s+al\.",
    r"\be\.g\.",
    r"\bi\.e\.",
    r"\bvs\.",
    r"\bDr\.",
    r"\bProf\.",
    r"\bMr\.",
    r"\bMrs\.",
    r"\bMs\.",
    r"\bFig\.",
    r"\bNo\.",
    r"\bVol\.",
    r"\bSt\.",
    r"\bU\.S\.",
]


@dataclass
class ParsedReference:
    """Structured representation of a single bibliographic reference."""

    ref_id: int
    raw_text: str
    title: str = ""
    authors: str = ""
    year: Optional[int] = None
    journal: str = ""
    doi: Optional[str] = None

    @property
    def has_doi(self) -> bool:
        return bool(self.doi)


@dataclass
class ParsedSentence:
    """A single sentence from the answer body along with its inline citation IDs."""

    index: int
    text: str
    cited_ids: List[int] = field(default_factory=list)

    @property
    def is_cited(self) -> bool:
        return len(self.cited_ids) > 0

    @property
    def is_stuffed(self) -> bool:
        """Section 4.3 audit criterion: stuffed sentence has >= 4 citations."""
        return len(set(self.cited_ids)) >= 4


@dataclass
class ParsedOutput:
    """Complete two-pass parse result of an LLM response."""

    body_text: str
    references_text: str
    sentences: List[ParsedSentence]
    references: List[ParsedReference]
    uncited_sentence_count: int
    total_sentence_count: int
    inline_marker_ids: Set[int]
    reference_list_ids: Set[int]
    dangling_inline_ids: Set[int]
    uncited_reference_ids: Set[int]
    stuffed_sentence_count: int
    claims_by_ref_id: Dict[int, List[str]]

    @property
    def num_references(self) -> int:
        return len(self.references)

    @property
    def id_mismatch_count(self) -> int:
        """Number of inline IDs that do not exist in the reference list."""
        return len(self.dangling_inline_ids)


def extract_doi(text: str) -> Optional[str]:
    """Extract and clean the first DOI string from a reference entry."""
    match = _DOI_RE.search(text)
    if not match:
        return None
    doi = match.group(1).strip()
    # Strip trailing punctuation frequently attached in prose/citations
    doi = doi.rstrip(".,;)]}>\"'")
    return doi if doi else None


def extract_year(text: str) -> Optional[int]:
    """Extract a plausible publication year (1900-2029) from a reference entry."""
    # Prefer parenthesized year e.g. (2018)
    paren_match = re.search(r"\((19\d{2}|20[0-2]\d)[a-z]?\)", text)
    if paren_match:
        return int(paren_match.group(1))
    matches = _YEAR_RE.findall(text)
    if not matches:
        return None
    return int(matches[0])


def parse_reference_fields(ref_id: int, raw_text: str) -> ParsedReference:
    """
    Heuristically decompose a raw bibliographic string into authors, year,
    title, journal, and DOI.

    Handles APA, Vancouver/NEJM, quoted-title, and period-separated styles.
    """
    cleaned = " ".join(raw_text.strip().split())
    doi = extract_doi(cleaned)
    year = extract_year(cleaned)

    # Remove explicit DOI/URL tail before splitting bibliographic segments
    text_no_doi = re.sub(
        r"(?:https?://\S+|doi\s*:\s*\S+|10\.\d{4,9}/\S+)",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip(" .;,")

    authors = ""
    title = ""
    journal = ""

    # Strategy 1: Quoted title  e.g. Author (2018). "Title here." Journal...
    quote_match = re.search(r'["“]([^"”]{8,})["”]', text_no_doi)
    if quote_match:
        title = quote_match.group(1).strip(" .,")
        before = text_no_doi[: quote_match.start()].strip(" .,")
        after = text_no_doi[quote_match.end() :].strip(" .,")
        authors = re.sub(r"\(?(?:19\d{2}|20[0-2]\d)[a-z]?\)?", "", before).strip(" .,")
        journal = re.sub(r"\(?(?:19\d{2}|20[0-2]\d)[a-z]?\)?", "", after).strip(" .,")
    else:
        # Strategy 2: Author (Year). Title. Journal...
        apa_match = re.match(
            r"^(?P<authors>.+?)\s*\((?P<year>19\d{2}|20[0-2]\d)[a-z]?\)\.?\s*(?P<rest>.+)$",
            text_no_doi,
        )
        if apa_match:
            authors = apa_match.group("authors").strip(" .,")
            rest = apa_match.group("rest").strip()
            parts = [p.strip() for p in re.split(r"\.\s+", rest) if p.strip()]
            if len(parts) >= 2:
                title = parts[0]
                journal = parts[1]
            elif len(parts) == 1:
                title = parts[0]
        else:
            # Strategy 3: Vancouver / period-delimited  Authors. Title. Journal. Year;Vol:Pages
            parts = [p.strip() for p in re.split(r"\.\s+", text_no_doi) if p.strip()]
            if len(parts) >= 3:
                authors = parts[0]
                title = parts[1]
                journal = parts[2]
            elif len(parts) == 2:
                authors = parts[0]
                title = parts[1]
            elif len(parts) == 1:
                title = parts[0]

    # Clean up trailing volume/issue/page numbers from journal string
    if journal:
        journal = re.split(r"[;:]|\b(?:19\d{2}|20[0-2]\d)\b|\b\d+\s*\(\d+\)", journal)[0]
        journal = journal.strip(" .,*_")

    # Strip markdown italics/bold markers from title & journal
    title = title.replace("*", "").replace("_", "").strip(" .,:;")
    journal = journal.replace("*", "").replace("_", "").strip(" .,:;")
    authors = authors.replace("*", "").replace("_", "").strip(" .,:;")

    # Fallback: if title ended up empty or too short, use the full cleaned text
    if len(title) < 5:
        title = text_no_doi

    return ParsedReference(
        ref_id=ref_id,
        raw_text=cleaned,
        title=title,
        authors=authors,
        year=year,
        journal=journal,
        doi=doi,
    )


def split_body_and_references(text: str) -> Tuple[str, str]:
    """
    Split a model completion into (body_text, references_text) using the last
    References / Bibliography header.
    """
    matches = list(_REF_HEADER_RE.finditer(text))
    if not matches:
        return text.strip(), ""
    last_match = matches[-1]
    body = text[: last_match.start()].strip()
    refs = text[last_match.end() :].strip()
    return body, refs


def parse_reference_list(references_text: str) -> List[ParsedReference]:
    """Pass 1: Parse numbered reference entries under the References header."""
    if not references_text.strip():
        return []

    matches = list(_REF_ITEM_START_RE.finditer(references_text))
    if not matches:
        # Fallback: non-empty bullet or plain lines if numbering was omitted
        refs: List[ParsedReference] = []
        for idx, line in enumerate(references_text.splitlines(), start=1):
            line = line.strip(" -•*\t")
            if len(line) >= 15:
                refs.append(parse_reference_fields(idx, line))
        return refs

    parsed_refs: List[ParsedReference] = []
    for i, m in enumerate(matches):
        ref_id_str = m.group(1) or m.group(2)
        ref_id = int(ref_id_str)
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(references_text)
        raw_entry = references_text[start:end].strip()
        if raw_entry:
            parsed_refs.append(parse_reference_fields(ref_id, raw_entry))
    return parsed_refs


def extract_inline_ids(text: str) -> List[int]:
    """
    Extract all numeric citation IDs from bracketed inline markers such as
    [1], [1, 2], [1-3], [1, 3–5].
    """
    ids: List[int] = []
    for match in _INLINE_BRACKET_RE.finditer(text):
        group_str = match.group(1)
        for token in re.split(r"[,;]", group_str):
            token = token.strip()
            if not token:
                continue
            range_match = re.match(r"^(\d+)\s*[-–—]\s*(\d+)$", token)
            if range_match:
                start_id = int(range_match.group(1))
                end_id = int(range_match.group(2))
                if start_id <= end_id and (end_id - start_id) <= 25:
                    ids.extend(range(start_id, end_id + 1))
                else:
                    ids.extend([start_id, end_id])
            elif token.isdigit():
                ids.append(int(token))
    return ids


def split_sentences(body_text: str) -> List[str]:
    """
    Split answer body into meaningful sentences while protecting abbreviations
    and decimal numbers.
    """
    if not body_text.strip():
        return []

    # Protect known abbreviations temporarily
    protected = body_text
    placeholders: Dict[str, str] = {}
    for idx, pattern in enumerate(_ABBREV_PATTERNS):
        def _replace(m: re.Match, p_idx: int = idx) -> str:
            key = f"__ABBR{p_idx}_{len(placeholders)}__"
            placeholders[key] = m.group(0)
            return key
        protected = re.sub(pattern, _replace, protected)

    # Protect decimals like 3.5 or p < 0.05
    protected = re.sub(r"(\d)\.(\d)", r"\1__DOT__\2", protected)

    sentences: List[str] = []
    for paragraph in re.split(r"\n+", protected):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        # Skip short markdown headings like "## Treatment"
        if paragraph.startswith("#") and len(paragraph.split()) <= 8:
            continue
        # Strip leading bullet symbols
        paragraph = re.sub(r"^[\-\*•]\s+", "", paragraph)
        # Normalize occasional ". [1]" -> " [1]." so trailing markers stay with their sentence
        paragraph = re.sub(
            r"([.!?])\s*(\[\s*\d+(?:\s*[-–—]\s*\d+)?(?:\s*[,;]\s*\d+(?:\s*[-–—]\s*\d+)?)*\s*\])",
            r" \2\1",
            paragraph,
        )
        raw_sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[\(\"“])", paragraph)
        for sent in raw_sents:
            sent = sent.replace("__DOT__", ".")
            for key, orig in placeholders.items():
                sent = sent.replace(key, orig)
            sent = sent.strip()
            # Keep sentences with at least 3 words to avoid noise fragments
            if len(sent.split()) >= 3:
                sentences.append(sent)
    return sentences


def parse_model_output(text: str) -> ParsedOutput:
    """
    Run the full two-pass parser on a model completion.

    Returns a ParsedOutput with all structured references, body sentences,
    coverage counts (k, |S|), ID mismatch diagnostics, and claim-to-reference
    mappings.
    """
    body_text, references_text = split_body_and_references(text)
    references = parse_reference_list(references_text)
    raw_sentences = split_sentences(body_text)

    parsed_sentences: List[ParsedSentence] = []
    inline_marker_ids: Set[int] = set()
    claims_by_ref_id: Dict[int, List[str]] = {}

    for idx, sent_text in enumerate(raw_sentences):
        cited_ids = extract_inline_ids(sent_text)
        ps = ParsedSentence(index=idx, text=sent_text, cited_ids=cited_ids)
        parsed_sentences.append(ps)
        inline_marker_ids.update(cited_ids)
        for cid in set(cited_ids):
            claims_by_ref_id.setdefault(cid, []).append(sent_text)

    uncited_count = sum(1 for s in parsed_sentences if not s.is_cited)
    stuffed_count = sum(1 for s in parsed_sentences if s.is_stuffed)
    ref_list_ids = {r.ref_id for r in references}

    dangling_inline_ids = inline_marker_ids - ref_list_ids
    uncited_reference_ids = ref_list_ids - inline_marker_ids

    return ParsedOutput(
        body_text=body_text,
        references_text=references_text,
        sentences=parsed_sentences,
        references=references,
        uncited_sentence_count=uncited_count,
        total_sentence_count=len(parsed_sentences),
        inline_marker_ids=inline_marker_ids,
        reference_list_ids=ref_list_ids,
        dangling_inline_ids=dangling_inline_ids,
        uncited_reference_ids=uncited_reference_ids,
        stuffed_sentence_count=stuffed_count,
        claims_by_ref_id=claims_by_ref_id,
    )
