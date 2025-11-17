import json
import re
from typing import List, Dict, Any

def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def load_template(path: str) -> List[Dict[str, Any]]:
    data = json.loads(read_text(path))
    if not isinstance(data, list):
        raise ValueError("Template JSON must be a list")
    return data

def sanitize_filename(name: str) -> str:
    name = (name or "").strip().replace("/", "-")
    name = re.sub(r"[^\w\u0600-\u06FF\-\s\.]", "", name)
    name = re.sub(r"\s+", " ", name)
    return name or "company"

_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

def _normalize_num(s: str) -> str:
    return (s or "").translate(_AR_DIGITS).strip()

def _is_table_line(line: str) -> bool:
    if line.count("|") >= 2:
        return True
    return bool(re.match(r"^\s*\|.*\|\s*$", line))

def _is_table_sep(line: str) -> bool:
    line = (line or "").strip()
    if "|" not in line:
        return False
    return bool(re.search(r"\|\s*:?-{3,}:?\s*(\||$)", line))

def extract_table_or_context(text: str, value: str, context_words: int = 16) -> str:
    text = (text or "").strip()
    value_raw = (value or "").strip()
    if not text or not value_raw:
        return value_raw
    value_norm = _normalize_num(value_raw)
    m = re.search(re.escape(value_raw), text, flags=re.IGNORECASE)
    if not m:
        norm_text = _normalize_num(text)
        candidates = [value_norm, value_norm.replace(",", "")]
        for cand in candidates:
            if not cand:
                continue
            m2 = re.search(re.escape(cand), norm_text, flags=re.IGNORECASE)
            if m2:
                m = m2
                break
    if not m:
        return value_raw
    pos = m.start()
    lines = text.splitlines()
    cum = 0
    line_idx = 0
    for i, line in enumerate(lines):
        next_cum = cum + len(line) + 1
        if cum <= pos < next_cum:
            line_idx = i
            break
        cum = next_cum
    if _is_table_line(lines[line_idx]) or _is_table_sep(lines[line_idx]):
        top = line_idx
        while top - 1 >= 0 and (lines[top-1].strip() and (_is_table_line(lines[top-1]) or _is_table_sep(lines[top-1]))):
            top -= 1
        bottom = line_idx
        while bottom + 1 < len(lines) and (lines[bottom+1].strip() and (_is_table_line(lines[bottom+1]) or _is_table_sep(lines[bottom+1]))):
            bottom += 1
        if top - 1 >= 0 and lines[top-1].strip() and (("إيضاح" in lines[top-1]) or ("بيان" in lines[top-1])):
            top -= 1
        table_block = "\n".join(lines[top:bottom+1]).strip()
        if table_block:
            return table_block
    start_pos = m.start()
    end_pos = m.end()
    before_text = text[:start_pos].strip()
    after_text = text[end_pos:].strip()
    words_before = re.findall(r"\S+", before_text)
    words_after = re.findall(r"\S+", after_text)
    before_context = " ".join(words_before[-context_words:]) if words_before else ""
    after_context = " ".join(words_after[:context_words]) if words_after else ""
    return f"{before_context} [{value_raw}] {after_context}".strip()

def extract_context_around_value(text: str, value: str, context_words: int = 16) -> str:
    return extract_table_or_context(text, value, context_words)

def extract_json_from_text(text: str) -> str:
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if m:
        return m.group(1).strip()
    starts = [i for i, ch in enumerate(text) if ch == "{"]
    best = None
    for s in starts:
        depth = 0
        for j in range(s, len(text)):
            ch = text[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    cand = text[s:j+1]
                    if (best is None) or (len(cand) > len(best)):
                        best = cand
                    break
    if best:
        return best.strip()
    raise ValueError("No JSON object found in response")

def clean_json_string(text: str) -> str:
    text = re.sub(r",\s*}", "}", text)
    text = re.sub(r",\s*]", "]", text)
    return text

def normalize_number(value: str) -> str:
    if not value:
        return value
    val = value
    val = re.sub(r'(دينار|فلس|JOD|JD|\$|€)', '', val, flags=re.IGNORECASE)
    if '(' in val and ')' in val:
        val = val.replace('(', '').replace(')', '')
        val = '-' + val
    val = _normalize_num(val)
    val = val.replace(',', '')
    val = val.strip()
    return val
