import re
from typing import List, Dict, Any, Tuple

_DIACRITICS_RE = re.compile(r"[\u064B-\u0652\u0670]")
def _normalize_ar(s: str) -> str:
    s = s.lower()
    s = s.replace("\u0640", "")
    s = (s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ٱ", "ا")
           .replace("ى", "ي"))
    s = _DIACRITICS_RE.sub("", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s

def _is_excluded_pattern(text: str) -> bool:
    norm = _normalize_ar(text)
    excluded = re.compile(r"(?:بيان|قائمة)\s+الدخل\s+الشامل\s+الموحد(?:ه?)?", re.M)
    return bool(excluded.search(norm))

SECTION_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("P&L", re.compile(
        r"(?:^|\n)\s*(?:بيان|قائمة)\s+(?:الدخل(?:\s+الشامل)?|الربح\s*او\s*الخساره(?:\s*و\s*الدخل\s*الشامل)?)(?:\b|[\s:–-])",
        re.M)),
    ("P&L", re.compile(
        r"(?:^|\n)\s*statement\s+of\s+(?:profit\s+or\s+loss(?:\s+and\s+other\s+comprehensive\s+income)?|comprehensive\s+income)\b",
        re.I|re.M)),
    ("SOFP", re.compile(
        r"(?:^|\n)\s*(?:بيان|قائمة)\s+المركز\s+المالي\b|(?:^|\n)\s*الميزانيه?\s+العموميه\b",
        re.M)),
    ("SOFP", re.compile(
        r"(?:^|\n)\s*statement\s+of\s+financial\s+position\b|balance\s+sheet\b",
        re.I|re.M)),
    ("EQUITY", re.compile(
        r"(?:^|\n)\s*(?:بيان|قائمة)\s+التغيرات\s+في\s+حقوق\s+الملكيه?\b",
        re.M)),
    ("EQUITY", re.compile(
        r"(?:^|\n)\s*statement\s+of\s+changes\s+in\s+equity\b",
        re.I|re.M)),
    ("CASHFLOW", re.compile(
        r"(?:^|\n)\s*(?:بيان|قائمة)\s+التدفقات\s+النقديه?\b",
        re.M)),
    ("CASHFLOW", re.compile(
        r"(?:^|\n)\s*statement\s+of\s+cash\s+flows?\b",
        re.I|re.M)),
    ("NOTES", re.compile(
        r"(?:^|\n)\s*(?:الايضاحات|إيضاحات|ايضاحات)\b.*?(?:حول|على)?\s*(?:القوائم|القوائم\s+الماليه)?",
        re.M)),
    ("NOTES", re.compile(
        r"(?:^|\n)\s*notes?\s+(?:to|on)\s+the\s+financial\s+statements?\b",
        re.I|re.M)),
    ("AUDIT", re.compile(
        r"(?:^|\n)\s*تقرير\s+(?:المدقق|مدقق\s+الحسابات)(?:\s+المستقل)?\b",
        re.M)),
    ("AUDIT", re.compile(
        r"(?:^|\n)\s*independent\s+auditor'?s\s+report\b",
        re.I|re.M)),
]

COMPANY_INFO_NOTE_RE = re.compile(
    r"(?:^|\n)\s*(?:\(\s*\d+\s*\)|ايضاح\s*(?:\(?\s*\d+\s*\)?)?)\s*[\s:–-]*\s*(?:معلومات\s+عامه?|تاسيس|تسجيل|نشاط|غايات|راس\s*المال|رقم\s*الوطني)",
    re.M)

YEAR_TITLE_RE = re.compile(
    r"(?:^|\n)\s*(?:للسنه?\s+المنتهيه|عن\s+السنه?\s+المنتهيه)\b|(?:^|\n)\s*for\s+the\s+year\s+ended\b|(?:^|\n)\s*fiscal\s+year\b",
    re.I|re.M)

def _detect_section(content: str) -> Tuple[str, str]:
    if _is_excluded_pattern(content):
        return ("", "UNKNOWN")
    
    norm = _normalize_ar(content)
    for tag, pat in SECTION_PATTERNS:
        m_ar = pat.search(norm if "P&L" in tag or tag in {"SOFP","EQUITY","CASHFLOW","NOTES","AUDIT"} else content)
        if m_ar:
            start = max(0, m_ar.start() - 80)
            end   = min(len(content), m_ar.end() + 80)
            snippet = content[start:end]
            line = next((ln.strip() for ln in snippet.splitlines() if ln.strip()), "")
            return (line[:120], tag)
    if YEAR_TITLE_RE.search(content):
        return ("عنوان سنة/فترة: للسنة المنتهية ...", "P&L")
    return ("", "UNKNOWN")

def split_into_pages(full_text: str) -> List[Dict[str, Any]]:
    header_re = re.compile(r"(?m)^={50,}\s*$\n\s*PAGE\s+(\d+)\s*$\n^={50,}\s*$")
    matches = list(header_re.finditer(full_text))
    if not matches:
        page_title, section_tag = _detect_section(full_text)
        return [{"page_num": 1, "content": full_text.strip(),
                 "page_title": page_title, "section_tag": section_tag}]
    pages: List[Dict[str, Any]] = []
    for i, m in enumerate(matches):
        page_num = int(m.group(1))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
        content = full_text[start:end]
        page_title, section_tag = _detect_section(content)
        pages.append({"page_num": page_num, "content": content,
                      "page_title": page_title, "section_tag": section_tag})
    return pages

def _is_company_info_page(content: str, section_tag: str) -> bool:
    norm = _normalize_ar(content)
    if section_tag == "NOTES" and COMPANY_INFO_NOTE_RE.search(norm):
        return True
    if COMPANY_INFO_NOTE_RE.search(norm):
        return True
    if re.search(r"(?:الرقم\s+الوطني|شهاده?\s+تسجيل|سجل\s+الشركات)", norm):
        return True
    return False

def find_relevant_pages(pages: List[Dict[str, Any]], category: str) -> List[int]:
    relevant: List[int] = []
    pages_to_scan = pages

    if category == "معلومات الشركة":
        for p in pages_to_scan:
            if _is_company_info_page(p["content"], p.get("section_tag", "UNKNOWN")):
                relevant.append(p["page_num"])

    elif category == "القطاع والسنة المالية":
        for p in pages_to_scan:
            if YEAR_TITLE_RE.search(p["content"]) or p.get("section_tag") in {"P&L","SOFP","EQUITY","CASHFLOW"}:
                relevant.append(p["page_num"])

    elif category == "البيانات المالية":
        for tag_group in ({"P&L"}, {"SOFP","EQUITY","CASHFLOW"}, {"NOTES"}):
            for p in pages_to_scan:
                if p.get("section_tag") in tag_group:
                    relevant.append(p["page_num"])
            if relevant:
                break

        if not relevant:
            for p in pages_to_scan:
                txt = p["content"]
                has_md_table = txt.count("|") > 5
                has_ascii_cols = bool(re.search(r"\n.*\S\s{2,}\S.*\n", txt))
                if has_md_table or has_ascii_cols:
                    relevant.append(p["page_num"])

    if not relevant:
        if category in ["معلومات الشركة", "القطاع والسنة المالية"]:
            relevant = list(range(1, min(len(pages) + 1, 12)))
        else:
            relevant = list(range(1, min(len(pages) + 1, 6)))

    seen = set()
    ordered = [n for n in relevant if not (n in seen or seen.add(n))]
    return ordered