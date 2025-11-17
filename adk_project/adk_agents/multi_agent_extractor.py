from typing import List, Dict, Any, Optional, Tuple
import re

from adk_project.adk import Model, MultiAgentOrchestrator, StateManager, ToolRegistry
from adk_project.adk.tools import FieldMatcherTool
from adk_project.adk_agents import ExtractionAgent, ValidatorAgent
from processors.text_processor import find_relevant_pages
from utils import extract_context_around_value
from prompts import AGENT_PROMPTS
from config import CONTEXT_WORDS
from processors.post_process import postprocess_final_values, normalize_if_numeric

class MultiAgentExtractor:
    
    def __init__(self, model: Model):

        self.state_manager = StateManager()
        self.tools = ToolRegistry()
        
        field_mappings = ExtractionAgent.FIELD_MAPPINGS
        self.tools.register(FieldMatcherTool(field_mappings=field_mappings))
        
        self.agents = {
            "company_info": ExtractionAgent(
                "CompanyInfo", 
                model, 
                AGENT_PROMPTS["company_info"],
                tools=self.tools,
                state_manager=self.state_manager
            ),
            "fiscal_year": ExtractionAgent(
                "FiscalYear", 
                model, 
                AGENT_PROMPTS["fiscal_year"],
                tools=self.tools,
                state_manager=self.state_manager
            ),
            "financial_data": ExtractionAgent(
                "FinancialData", 
                model, 
                AGENT_PROMPTS["financial_data"],
                tools=self.tools,
                state_manager=self.state_manager
            ),
        }
        self.validator = ValidatorAgent(
            model, 
            AGENT_PROMPTS["validator"],
            tools=self.tools,
            state_manager=self.state_manager
        )
        
        all_agents = {**self.agents, "validator": self.validator}
        self.orchestrator = MultiAgentOrchestrator(
            all_agents,
            state_manager=self.state_manager,
            tools=self.tools
        )
        
        self._re_thousands = re.compile(
            r"(?:\b|^)\s*(?:بالألف|بالالف|بالألف\s+من|بالالف\s+من|الاف|آلاف)\s+(?:الدنانير|دينار)\b",
            re.I
        )
        self._re_percent = re.compile(r"%")
        self._arabic_digits = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
        self._re_md_header = re.compile(r"^\s*\|.*\|\s*$", re.M)
        self._re_md_div = re.compile(r"^\s*\|\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|\s*$", re.M)
        self._re_ascii_row = re.compile(r"^[\s\-=_]{8,}$", re.M)
        self._re_block_gap = re.compile(r"\n\s*\n")
    
    def extract_from_pages(
        self,
        template_rows: List[Dict[str, Any]],
        pages: List[Dict[str, Any]]
    ) -> Dict[str, Optional[str]]:

        fields_by_category = {
            "معلومات الشركة": [],
            "القطاع والسنة المالية": [],
            "البيانات المالية": []
        }
        
        for row in template_rows:
            category = row.get("نوع البيانات")
            field = row.get("الحقل")
            if category in fields_by_category:
                fields_by_category[category].append(field)
        
        category_to_agent = {
            "معلومات الشركة": "company_info",
            "القطاع والسنة المالية": "fiscal_year",
            "البيانات المالية": "financial_data"
        }
        
        print("\n[ADK STEP 3A] Finding relevant pages")
        category_pages = {}
        for category in fields_by_category.keys():
            relevant = find_relevant_pages(pages, category)
            category_pages[category] = relevant
            print(f"  ✓ {category}: pages {relevant}")
        
        field_candidates: Dict[str, List[Tuple[str, str, int]]] = {
            row["الحقل"]: [] for row in template_rows
        }
        
        print("\n[ADK STEP 3B] Extract with ADK agents (Parallel Mode)")
        
        category_contexts = {}
        for category, fields in fields_by_category.items():
            if not fields:
                continue
            
            agent_name = category_to_agent[category]
            agent = self.agents[agent_name]
            relevant_page_nums = category_pages[category]
            
            print(f"\n  🤖 [ADK] {agent.name} processing {len(relevant_page_nums)} pages...")
            
            page_tasks = []
            page_info = []
            
            for page_num in relevant_page_nums:
                page = next((p for p in pages if p["page_num"] == page_num), None)
                if not page:
                    continue
                
                page_text = page["content"]
                header_multiplier = self._detect_multiplier_header_zone(page_text)
                
                context = {
                    'fields': fields,
                    'text': page_text
                }
                kwargs = {
                    'max_tokens': 5000,
                    'agent_hint': "financial" if category == "البيانات المالية" else None
                }
                
                page_tasks.append((context, kwargs))
                page_info.append((page_num, header_multiplier, page_text))
            
            category_contexts[category] = {
                "agent_name": agent_name,
                "agent_label": agent.name,
                "fields": fields,
                "page_tasks": page_tasks,
                "page_info": page_info
            }
        
        agent_page_tasks = {
            ctx["agent_name"]: ctx["page_tasks"]
            for ctx in category_contexts.values()
            if ctx["page_tasks"]
        }
        parallel_page_results = {}
        if agent_page_tasks:
            parallel_page_results = self.orchestrator.run_parallel_pages_batch(agent_page_tasks)
        
        for category, ctx in category_contexts.items():
            fields = ctx["fields"]
            agent_name = ctx["agent_name"]
            page_tasks = ctx["page_tasks"]
            page_info = ctx["page_info"]
            results = []
            if page_tasks:
                results = parallel_page_results.get(agent_name, [None] * len(page_tasks))
                if len(results) < len(page_tasks):
                    results = results + [None] * (len(page_tasks) - len(results))
            
            fields_found = set()
            for idx, result in enumerate(results):
                if not result or idx >= len(page_info):
                    continue
                
                page_num, header_multiplier, page_text = page_info[idx]
                print(f"    → Page {page_num}...", end=" ")
                
                extracted_count = 0
                for field, value in result.items():
                    if value and self._is_valid_value(field, value):
                        context_text = extract_context_around_value(page_text, value, CONTEXT_WORDS)
                        safe_value = normalize_if_numeric(field, value)
                        m_cell = self._detect_unit_multiplier(context_text or "")
                        m_table = self._detect_multiplier_table_section(page_text, value)
                        multiplier = max(m_cell, m_table, header_multiplier)
                        if multiplier > 1 and self._is_numeric_field(field):
                            scaled = self._scale_numeric_string(safe_value, multiplier)
                            if scaled is not None:
                                safe_value = scaled
                        if field == "رأس المال":
                            safe_value = safe_value.replace(",", "")
                            safe_value = re.sub(r"\.0*$", "", safe_value)
                        
                        if not context_text:
                            context_text = extract_context_around_value(page_text, safe_value, CONTEXT_WORDS)
                        
                        field_candidates[field].append((safe_value, context_text, page_num))
                        fields_found.add(field)
                        extracted_count += 1
                
                print(f"✓ ({extracted_count} fields)")
                
                if len(fields_found) >= len(fields):
                    print(f"    ⚡ All {len(fields)} fields found, skipping remaining pages")
                    break
        
        print("\n[ADK STEP 4] Validate with ADK Validator Agent (Parallel Mode)")
        
        validation_tasks = {}
        for field, candidates in field_candidates.items():
            if not candidates:
                continue
            
            unique_candidates = {}
            for value, context, page_num in candidates:
                if value not in unique_candidates:
                    unique_candidates[value] = (value, context, page_num)
            
            candidates_list = list(unique_candidates.values())
            
            if len(candidates_list) == 1:

                continue
            
            validation_tasks[field] = {
                'field': field,
                'candidates': candidates_list
            }
        
        validation_results = {}
        if validation_tasks:
            print(f"  🚀 [ADK ParallelAgent] Validating {len(validation_tasks)} fields in parallel...")
            
            validation_agent_tasks = {
                f"validator_{field}": (task, {})
                for field, task in validation_tasks.items()
            }
            
            temp_aliases = []
            for alias in validation_agent_tasks.keys():
                if alias not in self.orchestrator.agents:
                    self.orchestrator.agents[alias] = self.validator
                    temp_aliases.append(alias)
            
            parallel_results = self.orchestrator.run_parallel(
                validation_agent_tasks
            )
            
            for alias in temp_aliases:
                self.orchestrator.agents.pop(alias, None)
            
            for field, task in validation_tasks.items():
                task_key = f"validator_{field}"
                if task_key in parallel_results:
                    try:
                        best = parallel_results[task_key]
                        validation_results[field] = best
                        print(f"    ✓ {field[:40]} validated")
                    except Exception as e:
                        print(f"    ✗ {field[:40]} validation failed: {str(e)[:50]}")
                        validation_results[field] = validation_tasks[field]['candidates'][0][0]
                else:
                    try:
                        best = self.validator.run(task)
                        validation_results[field] = best
                        print(f"    ✓ {field[:40]} validated")
                    except Exception as e:
                        print(f"    ✗ {field[:40]} validation failed: {str(e)[:50]}")
                        validation_results[field] = validation_tasks[field]['candidates'][0][0]
        
        final_values = {}
        for field, candidates in field_candidates.items():
            if not candidates:
                final_values[field] = None
                print(f"  ✗ {field[:50]}: not found")
                continue
            
            unique_candidates = {}
            for value, context, page_num in candidates:
                if value not in unique_candidates:
                    unique_candidates[value] = (value, context, page_num)
            
            candidates_list = list(unique_candidates.values())
            
            if len(candidates_list) == 1:
                best = candidates_list[0][0]
                print(f"  ✓ {field[:40]}: single candidate")
            elif field in validation_results:
                best = validation_results[field]
                print(f"  ✓ {field[:40]}: validated ({len(candidates_list)} candidates)")
            else:

                best = candidates_list[0][0]
                print(f"  ✓ {field[:40]}: using first candidate")
            
            final_values[field] = best
        
        final_values = postprocess_final_values(final_values)
        final_values = self._clean_company_name(final_values)
        final_values = self._clean_capital_field(final_values)
        final_values = self._set_company_status(final_values)
        final_values = self._resolve_conflicts(final_values)
        
        self.state_manager.set_global("final_extracted_values", final_values)
        self.state_manager.set_global("extraction_summary", {
            "total_fields": len(template_rows),
            "filled_fields": sum(1 for v in final_values.values() if v),
            "pages_processed": len(pages)
        })
        
        return final_values
    
    def _detect_multiplier_header_zone(self, page_text: str) -> int:
        head = page_text[:1200]
        return self._detect_unit_multiplier(head)
    
    def _detect_multiplier_table_section(self, page_text: str, raw_value: str) -> int:
        if not raw_value:
            return 1
        idx = page_text.find(raw_value)
        if idx < 0:
            norm_val = raw_value.translate(self._arabic_digits)
            norm_val = re.sub(r"[^\d.-]", "", norm_val)
            if not norm_val:
                return 1
            m = re.search(re.escape(norm_val), page_text.translate(self._arabic_digits))
            idx = m.start() if m else -1
            if idx < 0:
                return 1
        start = max(0, idx - 1500)
        above = page_text[start:idx]
        cut_points = []
        for r in (self._re_block_gap, self._re_ascii_row, self._re_md_div, self._re_md_header):
            m = list(r.finditer(above))
            if m:
                cut_points.append(m[-1].end())
        if cut_points:
            above = above[max(cut_points):]
        return self._detect_unit_multiplier(above)
    
    def _detect_unit_multiplier(self, text: Optional[str]) -> int:
        if not text:
            return 1
        t = text.translate(self._arabic_digits)
        if self._re_thousands.search(t):
            return 1_000
        return 1
    
    def _scale_numeric_string(self, s: Optional[str], multiplier: int) -> Optional[str]:
        if not s or not isinstance(s, str):
            return None
        if self._re_percent.search(s):
            return s
        t = s.translate(self._arabic_digits)
        t = t.replace(",", "").strip()
        if self._re_thousands.search(t):
            if not re.fullmatch(r"-?\d+(?:\.\d+)?", t):
                return s
            if "." in t:
                t = t.split(".", 1)[0]
            try:
                val = int(t)
            except ValueError:
                return s
            return str(val * 1_000)
        if not re.fullmatch(r"-?\d+(?:\.\d+)?", t):
            return s
        try:
            val = int(t)
        except ValueError:
            return s
        return str(val * multiplier)
    
    def _is_numeric_field(self, field: str) -> bool:
        numeric_keywords = [
            "رأس المال", "الإيرادات", "كلفة", "مصاريف", "الربح",
            "فوائد", "تكلفة", "رسوم"
        ]
        return any(kw in field for kw in numeric_keywords)
    
    def _is_valid_value(self, field: str, value: str) -> bool:
        if not value or not value.strip():
            return False
        val = value.strip()
        if val.lower() in ["null", "none", "n/a"]:
            return False
        return True
    
    def _clean_company_name(self, final_values: Dict[str, Optional[str]]) -> Dict[str, Optional[str]]:
        company_name_field = "اسم الشركة"
        if company_name_field not in final_values or not final_values[company_name_field]:
            return final_values
        company_name = final_values[company_name_field]

        cleaned_name = company_name.strip()
        final_values[company_name_field] = cleaned_name
        return final_values
    
    def _clean_capital_field(self, final_values: Dict[str, Optional[str]]) -> Dict[str, Optional[str]]:
        capital_field = "رأس المال"
        if capital_field not in final_values or not final_values[capital_field]:
            return final_values
        capital_value = final_values[capital_field]
        arabic_to_english = {
            '٠': '0', '١': '1', '٢': '2', '٣': '3', '٤': '4',
            '٥': '5', '٦': '6', '٧': '7', '٨': '8', '٩': '9',
        }
        cleaned_value = capital_value
        for a, e in arabic_to_english.items():
            cleaned_value = cleaned_value.replace(a, e)
        cleaned_value = re.sub(r'[^\d,.]', '', cleaned_value)
        final_values[capital_field] = cleaned_value if cleaned_value else None
        return final_values
    
    def _set_company_status(self, final_values: Dict[str, Optional[str]]) -> Dict[str, Optional[str]]:
        status_field = "حالة الشركة"
        if status_field in final_values:
            final_values[status_field] = "نشطة"
        return final_values
    
    def _resolve_conflicts(self, final_values: Dict[str, Optional[str]]) -> Dict[str, Optional[str]]:

        return final_values
