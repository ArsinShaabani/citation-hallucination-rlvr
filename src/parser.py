# پارسر دوگذره برای استخراج ارجاعات انتهای متن (References) و نشانگرهای درون‌متنی ([1], [1-3])

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

# الگوهای رجکس برای پیدا کردن بخش مراجع، شماره‌ها، DOI، سال و ارجاعات داخل متن
_REF_HEADER_RE = re.compile(
    r"(?im)^[\s#*_\-]*\b(?:references|bibliography|works\s+cited|sources)\b[\s:*_\-]*$"
)
_REF_ITEM_START_RE = re.compile(r"(?m)^\s*(?:\[(\d{1,3})\]|(\d{1,3})[.)])\s+")
_DOI_RE = re.compile(
    r"(?:https?://(?:dx\.)?doi\.org/|doi\s*:\s*)?(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(19\d{2}|20[0-2]\d)\b")
_INLINE_BRACKET_RE = re.compile(
    r"\[(\s*\d+(?:\s*[-–—]\s*\d+)?(?:\s*[,;]\s*\d+(?:\s*[-–—]\s*\d+)?)*\s*)\]"
)

# مخفف‌هایی که نقطه‌ی آن‌ها نباید باعث شکستن جمله شود
_ABBREV_PATTERNS = [
    r"\bet\s+al\.", r"\be\.g\.", r"\bi\.e\.", r"\bvs\.",
    r"\bDr\.", r"\bProf\.", r"\bMr\.", r"\bMrs\.", r"\bMs\.",
    r"\bFig\.", r"\bNo\.", r"\bVol\.", r"\bSt\.", r"\bU\.S\.",
]


@dataclass
class ParsedReference:
    # ساختار هر رفرنس استخراج‌شده از لیست مراجع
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
    # هر جمله از بدنه پاسخ همراه با شماره ارجاعاتی که در آن آمده
    index: int
    text: str
    cited_ids: List[int] = field(default_factory=list)

    @property
    def is_cited(self) -> bool:
        return len(self.cited_ids) > 0

    @property
    def is_stuffed(self) -> bool:
        # طبق ممیزی بخش 4.3 مقاله، جمله با 4 ارجاع یا بیشتر انباشت ارجاع (cite-stuffing) حساب می‌شود
        return len(set(self.cited_ids)) >= 4


@dataclass
class ParsedOutput:
    # خروجی کامل پارس شدن پاسخ مدل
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
        # تعداد ارجاعات درون‌متنی که در لیست مراجع انتهای پاسخ وجود ندارند
        return len(self.dangling_inline_ids)


def extract_doi(text: str) -> Optional[str]:
    # استخراج شناسه DOI و پاک کردن علامت‌های نگارشی انتهای آن
    m = _DOI_RE.search(text)
    if not m:
        return None
    doi = m.group(1).strip().rstrip(".,;)]}>\"'")
    return doi or None


def extract_year(text: str) -> Optional[int]:
    # استخراج سال انتشار؛ اولویت با سال داخل پرانتز مثل (2018) است
    paren = re.search(r"\((19\d{2}|20[0-2]\d)[a-z]?\)", text)
    if paren:
        return int(paren.group(1))
    years = _YEAR_RE.findall(text)
    return int(years[0]) if years else None


def parse_reference_fields(ref_id: int, raw_text: str) -> ParsedReference:
    # جدا کردن نویسندگان، سال، عنوان و نام ژورنال از متن خام یک مرجع
    cleaned = " ".join(raw_text.strip().split())
    doi = extract_doi(cleaned)
    year = extract_year(cleaned)

    # حذف لینک و DOI برای اینکه جدا کردن بخش‌های دیگر تمیزتر انجام شود
    no_doi = re.sub(
        r"(?:https?://\S+|doi\s*:\s*\S+|10\.\d{4,9}/\S+)", "", cleaned, flags=re.IGNORECASE
    ).strip(" .;,")

    authors, title, journal = "", "", ""

    # حالت اول: عنوان داخل گیومه باشد
    quoted = re.search(r'["“]([^"”]{8,})["”]', no_doi)
    if quoted:
        title = quoted.group(1).strip(" .,")
        before = no_doi[: quoted.start()].strip(" .,")
        after = no_doi[quoted.end() :].strip(" .,")
        authors = re.sub(r"\(?(?:19\d{2}|20[0-2]\d)[a-z]?\)?", "", before).strip(" .,")
        journal = re.sub(r"\(?(?:19\d{2}|20[0-2]\d)[a-z]?\)?", "", after).strip(" .,")
    else:
        # حالت دوم: سبک APA مثل Author (2018). Title. Journal.
        apa = re.match(
            r"^(?P<authors>.+?)\s*\((?P<year>19\d{2}|20[0-2]\d)[a-z]?\)\.?\s*(?P<rest>.+)$",
            no_doi,
        )
        if apa:
            authors = apa.group("authors").strip(" .,")
            parts = [p.strip() for p in re.split(r"\.\s+", apa.group("rest").strip()) if p.strip()]
            title = parts[0] if len(parts) >= 1 else ""
            journal = parts[1] if len(parts) >= 2 else ""
        else:
            # حالت سوم: سبک ونکوور یا جداشده با نقطه (نویسنده. عنوان. ژورنال)
            parts = [p.strip() for p in re.split(r"\.\s+", no_doi) if p.strip()]
            if len(parts) >= 3:
                authors, title, journal = parts[0], parts[1], parts[2]
            elif len(parts) == 2:
                authors, title = parts[0], parts[1]
            elif len(parts) == 1:
                title = parts[0]

    # حذف شماره جلد و صفحه از انتهای نام ژورنال
    if journal:
        journal = re.split(r"[;:]|\b(?:19\d{2}|20[0-2]\d)\b|\b\d+\s*\(\d+\)", journal)[0]
        journal = journal.strip(" .,*_")

    title = title.replace("*", "").replace("_", "").strip(" .,:;")
    journal = journal.replace("*", "").replace("_", "").strip(" .,:;")
    authors = authors.replace("*", "").replace("_", "").strip(" .,:;")

    if len(title) < 5:
        title = no_doi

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
    # جدا کردن متن اصلی پاسخ از بخش References در انتهای خروجی
    matches = list(_REF_HEADER_RE.finditer(text))
    if not matches:
        return text.strip(), ""
    last = matches[-1]
    return text[: last.start()].strip(), text[last.end() :].strip()


def parse_reference_list(references_text: str) -> List[ParsedReference]:
    # گذر اول: پارس کردن آیتم‌های شماره‌دار لیست مراجع
    if not references_text.strip():
        return []

    matches = list(_REF_ITEM_START_RE.finditer(references_text))
    if not matches:
        # اگر مدل شماره‌گذاری نگذاشته بود، خطوط غیرخالی را به‌عنوان مرجع می‌گیریم
        refs: List[ParsedReference] = []
        for idx, line in enumerate(references_text.splitlines(), start=1):
            line = line.strip(" -•*\t")
            if len(line) >= 15:
                refs.append(parse_reference_fields(idx, line))
        return refs

    refs = []
    for i, m in enumerate(matches):
        ref_id = int(m.group(1) or m.group(2))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(references_text)
        entry = references_text[start:end].strip()
        if entry:
            refs.append(parse_reference_fields(ref_id, entry))
    return refs


def extract_inline_ids(text: str) -> List[int]:
    # استخراج شماره‌های داخل کروشه مثل [1] یا بازه‌ها مثل [1-3]
    ids: List[int] = []
    for m in _INLINE_BRACKET_RE.finditer(text):
        for tok in re.split(r"[,;]", m.group(1)):
            tok = tok.strip()
            if not tok:
                continue
            rng = re.match(r"^(\d+)\s*[-–—]\s*(\d+)$", tok)
            if rng:
                s, e = int(rng.group(1)), int(rng.group(2))
                if s <= e and (e - s) <= 25:
                    ids.extend(range(s, e + 1))
                else:
                    ids.extend([s, e])
            elif tok.isdigit():
                ids.append(int(tok))
    return ids


def split_sentences(body_text: str) -> List[str]:
    # جمله‌بندی بدنه پاسخ با حفظ مخفف‌ها و اعداد اعشاری
    if not body_text.strip():
        return []

    protected = body_text
    placeholders: Dict[str, str] = {}
    for idx, pat in enumerate(_ABBREV_PATTERNS):
        def _keep(m: re.Match, p_idx: int = idx) -> str:
            key = f"__ABBR{p_idx}_{len(placeholders)}__"
            placeholders[key] = m.group(0)
            return key
        protected = re.sub(pat, _keep, protected)

    protected = re.sub(r"(\d)\.(\d)", r"\1__DOT__\2", protected)

    sentences: List[str] = []
    for para in re.split(r"\n+", protected):
        para = para.strip()
        if not para or (para.startswith("#") and len(para.split()) <= 8):
            continue
        para = re.sub(r"^[\-\*•]\s+", "", para)
        # اگر مدل ارجاع را بعد از نقطه گذاشته باشد (. [1])، به داخل همان جمله منتقل می‌کنیم
        para = re.sub(
            r"([.!?])\s*(\[\s*\d+(?:\s*[-–—]\s*\d+)?(?:\s*[,;]\s*\d+(?:\s*[-–—]\s*\d+)?)*\s*\])",
            r" \2\1",
            para,
        )
        for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[\(\"“])", para):
            sent = sent.replace("__DOT__", ".")
            for key, orig in placeholders.items():
                sent = sent.replace(key, orig)
            sent = sent.strip()
            if len(sent.split()) >= 3:
                sentences.append(sent)
    return sentences


def parse_model_output(text: str) -> ParsedOutput:
    # اجرای کامل پارسر دوگذره روی خروجی مدل و استخراج آمارهای لازم برای پاداش و ممیزی
    body_text, refs_text = split_body_and_references(text)
    references = parse_reference_list(refs_text)
    raw_sents = split_sentences(body_text)

    parsed_sents: List[ParsedSentence] = []
    inline_ids: Set[int] = set()
    claims_by_ref: Dict[int, List[str]] = {}

    for idx, s_text in enumerate(raw_sents):
        cids = extract_inline_ids(s_text)
        parsed_sents.append(ParsedSentence(index=idx, text=s_text, cited_ids=cids))
        inline_ids.update(cids)
        for cid in set(cids):
            claims_by_ref.setdefault(cid, []).append(s_text)

    uncited = sum(1 for s in parsed_sents if not s.is_cited)
    stuffed = sum(1 for s in parsed_sents if s.is_stuffed)
    ref_ids = {r.ref_id for r in references}

    return ParsedOutput(
        body_text=body_text,
        references_text=refs_text,
        sentences=parsed_sents,
        references=references,
        uncited_sentence_count=uncited,
        total_sentence_count=len(parsed_sents),
        inline_marker_ids=inline_ids,
        reference_list_ids=ref_ids,
        dangling_inline_ids=inline_ids - ref_ids,
        uncited_reference_ids=ref_ids - inline_ids,
        stuffed_sentence_count=stuffed,
        claims_by_ref_id=claims_by_ref,
    )
