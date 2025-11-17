import json
from typing import Optional, List, Tuple, Dict

from adk_project.adk import LLMAgent, Model, ToolRegistry, StateManager
from utils import extract_json_from_text, clean_json_string

class ValidatorAgent(LLMAgent):
    
    def __init__(
        self, 
        model: Model, 
        prompt_template: str,
        tools: ToolRegistry = None,
        state_manager: StateManager = None
    ):
        super().__init__(
            name="Validator",
            model=model,
            instruction=prompt_template,
            max_tokens=300,
            temperature=0.0,
            max_retries=2,
            tools=tools,
            state_manager=state_manager,
        )
        self.prompt_template = prompt_template
    
    def run(self, context: Dict, **kwargs) -> Optional[str]:
        field = context.get('field')
        candidates_with_context = context.get('candidates', [])
        
        if not candidates_with_context:
            return None
        
        if len(candidates_with_context) == 1:
            return candidates_with_context[0][0]
        
        candidates_text = ""
        for idx, (value, context_text, page_num) in enumerate(candidates_with_context, 1):
            candidates_text += f"\nمرشح {idx} (صفحة {page_num}):\n"
            candidates_text += f"  القيمة: {value}\n"
            candidates_text += f"  السياق: {context_text}\n"
        
        user_input = self.prompt_template.format(field=field, candidates=candidates_text)
        
        try:
            response = super().run(user_input, max_tokens=300, temperature=0.0)
            json_str = extract_json_from_text(response)
            json_str = clean_json_string(json_str)
            result = json.loads(json_str)
            
            selected = result.get("selected_value")
            confidence = result.get("confidence", "low")
            reason = result.get("reason_code", "UNKNOWN")
            
            print(f"    🔍 Validator: {confidence} confidence ({reason})")
            
            return selected if selected else None
            
        except Exception as e:
            print(f"    ⚠ Validator failed: {str(e)[:100]}")
            return candidates_with_context[0][0]
