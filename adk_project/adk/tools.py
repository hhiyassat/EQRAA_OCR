from typing import Any, Dict, List, Optional, Callable
from abc import ABC, abstractmethod
import re
import json

class Tool(ABC):
    
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
    
    @abstractmethod
    def execute(self, **kwargs) -> Any:
        pass
    
    def __call__(self, **kwargs) -> Any:
        return self.execute(**kwargs)

class JSONExtractorTool(Tool):
    
    def __init__(self):
        super().__init__(
            name="extract_json",
            description="Extract JSON object from text response"
        )
    
    def execute(self, text: str, **kwargs) -> Dict[str, Any]:

        m = re.search(r"<JSON>\s*(\{.*?\})\s*</JSON>", text, flags=re.S)
        if m:
            return json.loads(m.group(1).strip())
        
        if '```' in text:
            m = re.search(r'```(?:json)?\s*(.*?)\s*```', text, flags=re.S)
            if m:
                try:
                    return json.loads(m.group(1).strip())
                except:
                    pass
        
        i, j = text.find('{'), text.rfind('}')
        if i != -1 and j != -1 and j > i:
            try:
                return json.loads(text[i:j + 1])
            except:
                pass
        
        raise ValueError("No valid JSON object found in response")

class JSONRepairTool(Tool):
    
    def __init__(self):
        super().__init__(
            name="repair_json",
            description="Repair malformed JSON strings"
        )
    
    def execute(self, json_str: str, **kwargs) -> Dict[str, Any]:
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            try:
                from json_repair import repair_json
                repaired = repair_json(json_str)
                return json.loads(repaired)
            except Exception as e:
                raise ValueError(f"Failed to repair JSON: {str(e)}")

class TextNormalizerTool(Tool):
    
    def __init__(self):
        super().__init__(
            name="normalize_arabic",
            description="Normalize Arabic text for comparison"
        )
    
    def execute(self, text: str, **kwargs) -> str:

        text = re.sub(r'[\u064B-\u065F\u0670]', '', text)

        text = text.replace('أ', 'ا').replace('إ', 'ا').replace('آ', 'ا')

        text = text.replace('ة', 'ه')

        text = text.replace('ـ', '')

        text = ' '.join(text.split())
        return text.strip().lower()

class FieldMatcherTool(Tool):
    
    def __init__(self, field_mappings: Optional[Dict[str, str]] = None):
        super().__init__(
            name="match_field",
            description="Match field names using fuzzy matching and mappings"
        )
        self.field_mappings = field_mappings or {}
        self.normalizer = TextNormalizerTool()
    
    def execute(
        self, 
        expected_field: str, 
        candidate_fields: List[str],
        **kwargs
    ) -> Optional[str]:

        for candidate in candidate_fields:
            if self.field_mappings.get(candidate) == expected_field:
                return candidate
        
        if expected_field in candidate_fields:
            return expected_field
        
        normalized_expected = self.normalizer.execute(expected_field)
        
        best_match = None
        best_score = 0
        
        for candidate in candidate_fields:
            normalized_candidate = self.normalizer.execute(candidate)
            
            if normalized_candidate == normalized_expected:
                return candidate
            
            if normalized_candidate in normalized_expected or normalized_expected in normalized_candidate:
                score = 90
            else:

                expected_words = set(normalized_expected.split())
                candidate_words = set(normalized_candidate.split())
                if expected_words and candidate_words:
                    overlap = len(expected_words & candidate_words)
                    total = len(expected_words | candidate_words)
                    score = (overlap / total) * 100 if total else 0
                else:
                    score = 0
            
            if normalized_candidate.replace('ال', '') == normalized_expected.replace('ال', ''):
                score = max(score, 95)
            
            if score > best_score and score >= 70:
                best_score = score
                best_match = candidate
        
        return best_match

class ToolRegistry:
    
    def __init__(self):
        self.tools: Dict[str, Tool] = {}
        self._register_default_tools()
    
    def _register_default_tools(self):
        self.register(JSONExtractorTool())
        self.register(JSONRepairTool())
        self.register(TextNormalizerTool())
    
    def register(self, tool: Tool):
        self.tools[tool.name] = tool
    
    def get(self, name: str) -> Optional[Tool]:
        return self.tools.get(name)
    
    def list_tools(self) -> List[str]:
        return list(self.tools.keys())
    
    def execute(self, tool_name: str, **kwargs) -> Any:
        tool = self.get(tool_name)
        if not tool:
            raise ValueError(f"Tool '{tool_name}' not found")
        return tool.execute(**kwargs)
