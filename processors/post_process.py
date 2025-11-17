import re
from typing import Dict, Optional

ARABIC_DIGITS   = "٠١٢٣٤٥٦٧٨٩"
ASCII_DIGITS    = "0123456789"
AR_THOUSANDS    = "\u066C"
AR_DECIMAL      = "\u066B"

NUMERIC_KEYWORDS = [
    "رأس المال",
    "الإيرادات من العقود مع العملاء",
    "الإيرادات",
    "كلفة المبيعات",
    "كلفة",
    "إجمالي الربح",
    "مصاريف إدارية",
    "مصاريف بيع وتوزيع",
    "مصاريف",
    "المسترد من",
    "مصروف",
    "خسارة التدني في قيمة الموجودات المالية",
    "مصاريف المسؤولية الاجتماعية",
    "الربح التشغيلي",
    "فوائد دائنة",
    "فوائد",
    "تكلفة التمويل",
    "إيرادات أخرى",
    "مصاريف أخرى",
    "ربح السنة قبل حصة المجموعة من الأرباح والخسائر من الشركات الحليفة والمشاريع المشتركة وقبل ضريبة الدخل",
    "حصة المجموعة من ارباح الشركات الحليفة والمشاريع المشتركة",
    "حصة المجموعة",
    "الربح قبل ضريبة الدخل",
    "الربح",
    "الخسائر",
    "ضريبة الدخل",
    "الضريبة",
    "ربح السنة",
    "رأس المال"
]

NUMERIC_VALUE_REGEX = re.compile(
    r"""^\s*
        [\(\-–—\u2212\s]*
        [\d{ar}\d]+(?:[,\u066C]?\d+)*
        (?:[.\u066B]\d+)?
        [\)\s\-–—\u2212]*
        \s*$""",
    re.VERBOSE
)

def normalize_if_numeric(field: str, value: Optional[str]) -> Optional[str]:
    if not value:
        return value
    if any(keyword in field for keyword in NUMERIC_KEYWORDS):
        arabic_to_english = {
            '٠': '0', '١': '1', '٢': '2', '٣': '3', '٤': '4',
            '٥': '5', '٦': '6', '٧': '7', '٨': '8', '٩': '9',
        }
        cleaned = value
        for a, e in arabic_to_english.items():
            cleaned = cleaned.replace(a, e)
        cleaned = re.sub(r'[^\d,.\-\(\)]', '', cleaned)
        return cleaned if cleaned else value
    return value

def postprocess_final_values(final_values: Dict[str, Optional[str]]) -> Dict[str, Optional[str]]:
    company_name_field = "اسم الشركة"
    if company_name_field in final_values and final_values[company_name_field]:
        final_values[company_name_field] = final_values[company_name_field].strip()
    
    capital_field = "رأس المال"
    if capital_field in final_values and final_values[capital_field]:
        value = final_values[capital_field]
        arabic_to_english = {
            '٠': '0', '١': '1', '٢': '2', '٣': '3', '٤': '4',
            '٥': '5', '٦': '6', '٧': '7', '٨': '8', '٩': '9',
        }
        cleaned = value
        for a, e in arabic_to_english.items():
            cleaned = cleaned.replace(a, e)
        cleaned = re.sub(r'[^\d,.]', '', cleaned)
        final_values[capital_field] = cleaned if cleaned else None
    
    status_field = "حالة الشركة"
    if status_field not in final_values:
        final_values[status_field] = "نشطة"
    
    return final_values
