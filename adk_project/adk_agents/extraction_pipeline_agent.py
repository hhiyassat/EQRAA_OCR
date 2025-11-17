from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from adk_project.adk import Agent, Model, ToolRegistry, StateManager
from processors.text_processor import split_into_pages
from .multi_agent_extractor import MultiAgentExtractor


class ExtractionPipelineAgent(Agent):
    """Agent that runs the multi-agent extraction and validation pipeline."""

    def __init__(
        self,
        name: str,
        model: Model,
        template_rows: List[Dict[str, Any]],
        tools: Optional[ToolRegistry] = None,
        state_manager: Optional[StateManager] = None,
    ):
        super().__init__(name=name, model=model, tools=tools, state_manager=state_manager)
        self.template_rows = template_rows

    def run(self, context: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        template_rows = context.get("template_rows", self.template_rows)
        ocr_payload = self.state_manager.get_global("ocr_payload")

        if not ocr_payload:
            raise ValueError("OCR payload not available in state manager.")

        ocr_text = ocr_payload.get("text", "")
        pages = split_into_pages(ocr_text)

        def run_extraction():
            extractor = MultiAgentExtractor(self.model)
            return extractor.extract_from_pages(template_rows, pages)

        with ThreadPoolExecutor(max_workers=1) as executor:
            final_values = executor.submit(run_extraction).result()

        self.state_manager.set_global("final_values", final_values)

        return {
            "final_values": final_values,
            "pages": pages,
        }

