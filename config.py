import os
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TEMPLATE_PATH = os.environ.get("TEMPLATE_PATH", "DATA.json")
OCR_TEXT_FILE = os.environ.get(
    "OCR_TEXT_FILE",
    "../ocr_extraction_agent/ocr_v0.1.0/data/ميزانية شركة بيرويا  2024_250930_132313.EXACT_LAYOUT.qwen.txt"
)

DEFAULT_PDF_PATH = os.path.join(
    BASE_DIR,
    "adk_project",
    "assets",
    "FS 2023-اقرأ (Final Scan).pdf"
)
PDF_INPUT_PATH = os.environ.get("PDF_INPUT_PATH", DEFAULT_PDF_PATH)

OUT_DIR = os.environ.get("OUT_DIR", "data")
OUTPUT_DIR = OUT_DIR
os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))

MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-VL-7B-Instruct")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32
MAX_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "3000"))
RETRIES = int(os.environ.get("RETRIES_PER_CALL", "2"))
SLEEP_RETRY = float(os.environ.get("SLEEP_BETWEEN_RETRIES", "0.5"))
CONTEXT_WORDS = int(os.environ.get("CONTEXT_WORDS", "20"))
MAX_OCR_PAGES = int(os.environ.get("MAX_OCR_PAGES", "7"))
OCR_RENDER_DPI = int(os.environ.get("OCR_RENDER_DPI", "300"))
OCR_CONCURRENCY = int(os.environ.get("OCR_CONCURRENCY", "2"))
OCR_USE_CACHE = os.environ.get("OCR_USE_CACHE", "true").lower() == "true"

AGENT_CONFIG = {
    "company_info": {
        "max_tokens": 1000,
        "text_limit": 300,
    },
    "fiscal_year": {
        "max_tokens": 512,
        "text_limit": 150,
    },
    "financial_data": {
        "max_tokens": 3000,
        "text_limit": 8000,
    },
    "validator": {
        "max_tokens": 256,
        "text_limit": 2000,
    }
}