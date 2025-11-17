import json
import re
import time
from typing import Any, Dict, List, Optional

from adk_project.adk import LLMAgent, Model, ToolRegistry, StateManager
from adk_project.adk.tools import FieldMatcherTool
from config import SLEEP_RETRY
from utils import clean_json_string

class ExtractionAgent(LLMAgent):
    
    FIELD_MAPPINGS = {
        "المبيعات": "الإيرادات من العقود مع العملاء (إيضاح 21)",
        "الإيرادات": "الإيرادات من العقود مع العملاء (إيضاح 21)",
        "إيرادات المبيعات": "الإيرادات من العقود مع العملاء (إيضاح 21)",
        "كلفة المبيعات": "كلفة المبيعات (إيضاح 24)",
        "مجمل الربح": "إجمالي الربح (إيضاح 21)",
        "المصاريف الإدارية": "مصاريف إدارية (إيضاح 25)",
        "مصاريف البيع والتوزيع": "مصاريف بيع وتوزيع (إيضاح 27)",
        "الربح التشغيلي": "الربح التشغيلي",
        "الربح قبل الضريبة": "الربح قبل ضريبة الدخل",
        "ضريبة الدخل": "ضريبة الدخل (إيضاح 23)",
        "ربح السنة": "ربح السنة",
    }
    
    def __init__(
        self,
        name: str,
        model: Model,
        prompt_template: str,
        max_tokens: int = 3000,
        tools: ToolRegistry = None,
        state_manager: StateManager = None,
    ):

        super().__init__(
            name=name,
            model=model,
            instruction=prompt_template,
            max_tokens=max_tokens,
            temperature=0.0,
            max_retries=2,
            tools=tools,
            state_manager=state_manager,
        )
        self.prompt_template = prompt_template
    
    def extract_json_robust(self, response: str) -> Dict[str, Any]:
        try:

            return self.tools.execute("extract_json", text=response)
        except Exception:

            m = re.search(r"<JSON>\s*(\{.*?\})\s*</JSON>", response, flags=re.S)
            if m:
                return json.loads(m.group(1).strip())
            
            if '```' in response:
                m = re.search(r'```(?:json)?\s*(.*?)\s*```', response, flags=re.S)
                if m:
                    return json.loads(m.group(1).strip())
            
            i, j = response.find('{'), response.rfind('}')
            if i != -1 and j != -1 and j > i:
                return json.loads(response[i:j + 1])
            raise ValueError("No JSON object found in response")
    
    def clean_json_response(self, s: str) -> str:
        s = re.sub(r'```(?:json)?\s*|\s*```', '', s)
        s = re.sub(r'(:\s*)(\d{1,3}(?:,\d{3})+)(\s*(?=[,}]))', r'\1"\2"\3', s)
        s = re.sub(r'(:\s*)(\d+\s*/\s*\d+)(\s*(?=[,}]))', r'\1"\2"\3', s)
        s = re.sub(r'(:\s*)\((\d{1,3}(?:,\d{3})*|\d+)\)(\s*(?=[,}]))', r'\1"-\2"\3', s)
        s = re.sub(r',(\s*[}\]])', r'\1', s)
        lines = s.splitlines()
        if lines:
            last = lines[-1]
            if re.match(r'^\s*"\S[^"]*$', last):
                lines = lines[:-1]
            s = '\n'.join(lines)
        open_b, close_b = s.count('{'), s.count('}')
        if open_b > close_b:
            s += '}' * (open_b - close_b)
        return s
    
    def try_parse_json(self, s: str) -> Dict[str, Any]:
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            try:

                return self.tools.execute("repair_json", json_str=s)
            except Exception:
                raise
    
    def normalize_arabic_text(self, text: str) -> str:
        text = re.sub(r'[\u064B-\u065F\u0670]', '', text)
        text = text.replace('أ', 'ا').replace('إ', 'ا').replace('آ', 'ا')
        text = text.replace('ة', 'ه')
        text = text.replace('ـ', '')
        text = ' '.join(text.split())
        return text.strip().lower()
    
    def normalize_field_name(self, field: str) -> str:
        normalized = re.sub(r'\s*\(إيضاح\s+\d+\)', '', field)
        normalized = ' '.join(normalized.split())
        return normalized.strip()
    
    def find_best_matching_key(self, expected_field: str, result_keys: List[str]) -> Optional[str]:
        try:

            return self.tools.execute(
                "match_field",
                expected_field=expected_field,
                candidate_fields=result_keys
            )
        except Exception:

            if expected_field in result_keys:
                return expected_field
            return None
    
    def run(self, context: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        fields = context.get('fields', [])
        text = context.get('text', '')
        max_retries = kwargs.get('max_retries', 1)
        agent_hint = kwargs.get('agent_hint')
        
        fields_str = "\n".join(f"- {f}" for f in fields)
        user_input = self.prompt_template.format(fields=fields_str, text=text)
        
        max_new_tokens = 5000 if agent_hint == "financial" else 3000
        max_new_tokens = kwargs.get('max_tokens', max_new_tokens)
        
        for attempt in range(max_retries + 1):
            try:
                response = super().run(
                    user_input,
                    max_tokens=max_new_tokens,
                    temperature=0.0
                )
                
                refusal_phrases = [
                    "لم يتم تقديم", "لا يمكنني", "يرجى تقديم",
                    "not provided", "cannot extract", "please provide"
                ]
                if any(phrase.lower() in response.lower() for phrase in refusal_phrases):
                    if attempt < max_retries:
                        time.sleep(SLEEP_RETRY)
                        continue
                    else:
                        return {field: None for field in fields}
                
                result = self.extract_json_robust(response)

                result = {k: v for k, v in result.items() if v is not None}
                
                result_keys = list(result.keys())
                field_mapping: Dict[str, Optional[str]] = {}
                
                for expected_field in fields:
                    matched = self.find_best_matching_key(expected_field, result_keys)
                    field_mapping[expected_field] = matched
                    

                
                normalized: Dict[str, Any] = {}
                for field in fields:
                    mapped_key = field_mapping.get(field)
                    value = result.get(mapped_key) if mapped_key else None
                    
                    if value is None:
                        normalized[field] = None
                        continue
                    if isinstance(value, (int, float)):
                        normalized[field] = str(value)
                        continue
                    
                    if isinstance(value, str):
                        clean_val = value.strip()
                        if field == "اسم الشركة":
                            legal_forms = [
                                r'\(ذات مسؤولية محدودة\)', r'\(شركة ذات مسؤولية محدودة\)',
                                r'ذات مسؤولية محدودة', r'ذ\.م\.م', r'ذ م م',
                                r'\(LLC\)', r'LLC', r'Limited Liability Company',
                            ]
                            for form in legal_forms:
                                clean_val = re.sub(form, '', clean_val, flags=re.I).strip()
                            if clean_val.startswith("شركة "):
                                clean_val = clean_val[5:].strip()
                        
                        normalized[field] = clean_val if clean_val.lower() not in {"", "null", "none", "n/a"} else None
                    else:
                        normalized[field] = str(value)
                
                return normalized
                
            except (json.JSONDecodeError, ValueError) as e:
                print(f"    ⚠ JSON parse error: {str(e)[:100]}")
                if attempt < max_retries:
                    print(f"    ⚠ {self.name} retry {attempt + 1}/{max_retries}")
                    time.sleep(SLEEP_RETRY)
                else:
                    print(f"    ✗ {self.name} failed after {max_retries} retries")
                    return {field: None for field in fields}
            
            except Exception as e:
                print(f"    ⚠ Error: {str(e)[:100]}")
                if attempt < max_retries:
                    print(f"    ⚠ {self.name} retry {attempt + 1}/{max_retries}")
                    time.sleep(SLEEP_RETRY)
                else:
                    print(f"    ✗ {self.name} failed: {str(e)[:100]}")
                    return {field: None for field in fields}
