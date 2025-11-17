import asyncio
import os
import sys
import json
import time
import uuid

from google.adk.agents import SequentialAgent
from google.adk.runners import InMemoryRunner
from google.genai.types import Content, Part

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import TEMPLATE_PATH, OUT_DIR, DEVICE, PDF_INPUT_PATH
from utils import load_template, sanitize_filename
from adk_project.adk import Model, ToolRegistry, StateManager
from adk_project.adk_agents import OcrAgent, ExtractionPipelineAgent
from adk_project.adk.orchestrator import ADKCompatibleAgent

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADK_DIR = os.path.dirname(os.path.abspath(__file__))


def resolve_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.join(ROOT_DIR, path)


def run_pipeline_sequential(sub_agents):
    seq_agent = SequentialAgent(name="PipelineSequential", sub_agents=sub_agents)

    async def execute():
        runner = InMemoryRunner(agent=seq_agent, app_name="PipelineApp")
        content = Content(role="user", parts=[Part(text="execute pipeline")])
        session_id = f"pipeline_{uuid.uuid4().hex[:8]}"
        user_id = "pipeline_user"
        outputs = {}
        session = await runner.session_service.create_session(
            app_name=runner.app_name,
            user_id=user_id,
            session_id=session_id
        )

        async for event in runner.run_async(
            user_id=user_id,
            session_id=session.id,
            new_message=content
        ):
            if getattr(event, "author", None):
                metadata = getattr(event, "custom_metadata", None) or {}
                if "output" in metadata:
                    outputs[event.author] = metadata["output"]
        return outputs

    return asyncio.run(execute())


start = time.time()

print("[MAIN] Loading template...")
template_rows = load_template(resolve_path(TEMPLATE_PATH))
print(f"[MAIN] Template rows loaded: {len(template_rows)}")

use_server = os.environ.get('USE_MODEL_SERVER', 'true').lower() == 'true'
print(f"[MAIN] Initializing shared model (use_server={use_server})")
model = Model(device=DEVICE, use_server=use_server)

pdf_path = resolve_path(PDF_INPUT_PATH) if PDF_INPUT_PATH else None
if not pdf_path or not os.path.exists(pdf_path):
    raise FileNotFoundError("PDF_INPUT_PATH is not set or file does not exist.")
print(f"[MAIN] PDF path resolved: {pdf_path}")

state_manager = StateManager()
tools = ToolRegistry()

ocr_output_dir = os.path.join(ADK_DIR, "data", "ocr_output")
ocr_agent = OcrAgent(
    name="DocumentOCR",
    model=model,
    output_dir=ocr_output_dir,
    tools=tools,
    state_manager=state_manager,
)

extraction_agent = ExtractionPipelineAgent(
    name="ExtractionPipeline",
    model=model,
    template_rows=template_rows,
    tools=tools,
    state_manager=state_manager,
)

pipeline_agents = [
    ADKCompatibleAgent(
        name="DocumentOCR",
        agent=ocr_agent,
        context={"pdf_path": pdf_path, "max_pages": 17},
        kwargs={}
    ),
    ADKCompatibleAgent(
        name="ExtractionPipeline",
        agent=extraction_agent,
        context={"template_rows": template_rows},
        kwargs={}
    ),
]

print("[MAIN] Executing sequential pipeline...")
pipeline_outputs = run_pipeline_sequential(pipeline_agents)
ocr_payload = pipeline_outputs.get("DocumentOCR")
extraction_payload = pipeline_outputs.get("ExtractionPipeline")

if not extraction_payload:
    raise RuntimeError("Extraction pipeline did not produce results.")

final_values = extraction_payload["final_values"]
pages = extraction_payload["pages"]

print("[MAIN] Pipeline execution completed")

output_rows = [
    {
        "نوع البيانات": r["نوع البيانات"],
        "الحقل": r["الحقل"],
        "القيمة": final_values.get(r["الحقل"])
    }
    for r in template_rows
]

company = sanitize_filename(final_values.get("اسم الشركة") or "company")
date_str = time.strftime("%Y%m%d", time.localtime())

if "OUT_DIR" in os.environ:
    out_dir = resolve_path(OUT_DIR)
else:
    out_dir = os.path.join(ADK_DIR, "data")

os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, f"{company}_adk_{date_str}.json")

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(output_rows, f, ensure_ascii=False, indent=2)

filled = sum(1 for r in output_rows if r["القيمة"])
elapsed = time.time() - start
pages_processed = len(pages) if isinstance(pages, list) else 0

print(f"Saved {out_path}")
print(f"Filled fields: {filled}/{len(output_rows)}")
print(f"Pages processed: {pages_processed}")
print(f"Time: {elapsed:.2f}s")

model.close()
