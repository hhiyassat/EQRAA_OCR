import os
import hashlib
from typing import Any, Dict, List, Optional

import fitz
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed

from adk_project.adk import Agent, Model, ToolRegistry, StateManager
from config import MAX_OCR_PAGES, OCR_RENDER_DPI, OCR_CONCURRENCY, OCR_USE_CACHE
from utils import sanitize_filename
GEN_MAX_NEW_TOKENS = 750

ARABIC_LAYOUT_INSTRUCTION = (
    "أنت نظام نسخ (OCR) دقيق. انسخ كل ما يظهر في الصورة نصاً خاماً "
    "وبالضبط كما هو، مع المحافظة على التخطيط والمحاذاة، وبدون أي شرح أو تنسيق إضافي.\n\n"
    "متطلبات حاسمة:\n"
    "0) لا تترجم ولا تُصلِح ولا تُلخّص. انسخ كل شيء مرئي (النصوص، الأختام، الترويسات...)\n"
    "1) حافِظ على فواصل الأسطر تماماً كما تظهر. لا تُضِف أسطرًا ولا تحذف.\n"
    "2) استخدم المسافة U+0020 فقط للمحاذاة الأفقية. لا تستخدم tab. لا تدمج المسافات "
    "المتتالية ولا تحذف المسافات في بدايات/نهايات الأسطر.\n"
    "3) النص العربي من اليمين إلى اليسار: أضِف علامة الاتجاه RLM (U+200F) في بداية كل "
    "سطر عربي، واستعملها قبل علامات الترقيم أو الرموز المحايدة داخل السطر لضمان ترتيبها الصحيح. "
    "لا تُبدّل ترتيب الأعمدة أو الكلمات.\n"
    "4) حافِظ على التشكيل (الفتحة/الضمة/الكسرة…)، الكشيدة U+0640، الهمزات، والنقاط؛ "
    "ممنوع أي تطبيع حروفي (لا تحويل ى↔ي أو ة↔ه).\n"
    "5) انسخ الأرقام والرموز كما هي في الصورة (هندية/عربية، الفواصل، العلامات). لا تغيّر الصيغة.\n"
    "6) الجداول: استخدم محارف رسم الصناديق ─ │ ┌ ┐ └ ┘ لرسم الحدود كما تظهر، "
    "وأضِف مسافات داخل الخلايا لتطابق عرض الأعمدة. إذا لم تكن الحدود مرسومة في الصورة، "
    "فاصطف الأعمدة بالمسافات فقط. لا تستخدم Markdown ما لم يكن الجدول نفسه مرسوماً بعلامات | و- في الصورة.\n"
    "7) القوائم وعلامات الاختيار: استخدم • للنقاط، و[ ] أو [x] حسب ما يظهر.\n"
    "8) العناصر غير النصية (LOGO/STAMP): اكتبها بين أقواس مربعة مثل [STAMP] و انسخ أي نص داخلها.\n"
    "9) المخرجات: نص خام فقط بدون أكواد أو وسوم أو Markdown، وبنفس الترتيب والمسافات.\n"
    "الهدف: في خط أحادي العرض، يجب أن يبدو الناتج مطابقاً للصورة تماماً من حيث التموضع والمحاذاة.\n"
)


class OcrAgent(Agent):
    """ADK Agent wrapper around the OCR pipeline calling the model server API."""

    def __init__(
        self,
        name: str,
        model: Model,
        output_dir: Optional[str] = None,
        dpi: int = OCR_RENDER_DPI,
        server_url: Optional[str] = None,
        tools: Optional[ToolRegistry] = None,
        state_manager: Optional[StateManager] = None,
        default_max_pages: Optional[int] = MAX_OCR_PAGES,
        concurrency: Optional[int] = OCR_CONCURRENCY,
        use_cache: Optional[bool] = OCR_USE_CACHE,
    ):
        super().__init__(name=name, model=model, tools=tools, state_manager=state_manager)
        self.output_dir = output_dir
        self.dpi = dpi
        self.server_url = server_url or os.environ.get("MODEL_SERVER_URL", "http://localhost:5000")
        self.default_max_pages = default_max_pages
        self.concurrency = max(1, concurrency or 1)
        self.use_cache = bool(use_cache)
        self._cache_dir = None

    def run(self, context: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        pdf_path = context.get("pdf_path")
        if not pdf_path:
            raise ValueError("OCRAgent requires 'pdf_path' in context.")
        pdf_path = os.path.abspath(pdf_path)
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        save_output = kwargs.get("save_output", True)
        target_dir = self.output_dir

        base_name = os.path.splitext(os.path.basename(pdf_path))[0]
        doc_cache_key = self._build_document_key(pdf_path)

        with fitz.open(pdf_path) as doc:
            num_pages = doc.page_count

            max_pages = context.get("max_pages")
            if max_pages is None:
                max_pages = self.default_max_pages
            total_pages = num_pages if max_pages is None else min(num_pages, max_pages)

            page_texts: List[Optional[str]] = [None] * total_pages
            pending: List[tuple] = []

            for idx in range(total_pages):
                page_number = idx + 1
                cached_text = self._load_cached_page(doc_cache_key, page_number) if self.use_cache else None
                if cached_text is not None:
                    print(f"[OCR] Page {page_number} cache hit (len={len(cached_text)})")
                    page_texts[idx] = cached_text
                    continue

                print(f"[OCR] Rendering page {page_number}/{total_pages}")
                page_img = self._render_pdf_page(doc, idx)
                pending.append((idx, page_number, page_img))

            if pending:
                worker_count = min(self.concurrency, len(pending))
                print(f"[OCR] Transcribing {len(pending)} pages with {worker_count} worker(s)...")
                with ThreadPoolExecutor(max_workers=worker_count) as executor:
                    futures = {
                        executor.submit(self._transcribe_page, task[2]): (task[0], task[1])
                        for task in pending
                    }
                    for future in as_completed(futures):
                        idx, page_number = futures[future]
                        page_text = future.result()
                        self._store_page_cache(doc_cache_key, page_number, page_text)
                        page_texts[idx] = page_text
                        print(f"[OCR] Page {page_number} transcription complete (len={len(page_text)})")

        combined_parts: List[str] = []
        pages_payload: List[Dict[str, Any]] = []

        for idx, page_text in enumerate(page_texts):
            if page_text is None:
                continue
            combined_parts.append(f"\n{'=' * 70}\nPAGE {idx + 1}\n{'=' * 70}\n\n")
            combined_parts.append(page_text)
            combined_parts.append("\n")
            pages_payload.append(
                {
                    "page_num": idx + 1,
                    "content": page_text,
                }
            )

        combined_text = "".join(combined_parts).lstrip()

        output_path = None
        if save_output and target_dir:
            os.makedirs(target_dir, exist_ok=True)
            base_name = os.path.splitext(os.path.basename(pdf_path))[0]
            output_path = os.path.join(target_dir, f"{base_name}.EXACT_LAYOUT.qwen.txt")
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(combined_text)

        self.state_manager.set_global(
            "ocr_payload",
            {
                "text": combined_text,
                "output_path": output_path,
                "page_count": total_pages,
            }
        )

        self.state_manager.record_agent_execution(
            agent_name=self.name,
            input_context={"pdf_path": pdf_path},
            output={"output_path": output_path, "pages": num_pages},
            success=True,
        )

        return {
            "text": combined_text,
            "pages": pages_payload,
            "output_path": output_path,
            "page_count": num_pages,
        }

    def _transcribe_page(self, page_img: Image.Image) -> str:
        return self.model.transcribe_image(
            image=page_img,
            instruction=ARABIC_LAYOUT_INSTRUCTION,
            max_tokens=GEN_MAX_NEW_TOKENS
        )

    def _render_pdf_page(self, doc: fitz.Document, page_index: int) -> Image.Image:
        page = doc.load_page(page_index)
        pix = page.get_pixmap(dpi=self.dpi, alpha=False)
        return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

    def _cache_dir_path(self) -> Optional[str]:
        if not self.output_dir or not self.use_cache:
            return None
        if self._cache_dir is None:
            self._cache_dir = os.path.join(self.output_dir, "cache")
            os.makedirs(self._cache_dir, exist_ok=True)
        return self._cache_dir

    def _cache_path(self, doc_key: str, page_number: int) -> Optional[str]:
        cache_dir = self._cache_dir_path()
        if not cache_dir:
            return None
        safe_key = sanitize_filename(doc_key)
        return os.path.join(cache_dir, f"{safe_key}.page_{page_number}.txt")

    def _load_cached_page(self, doc_key: str, page_number: int) -> Optional[str]:
        cache_path = self._cache_path(doc_key, page_number)
        if not cache_path or not os.path.exists(cache_path):
            return None
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception:
            return None

    def _store_page_cache(self, doc_key: str, page_number: int, text: str):
        cache_path = self._cache_path(doc_key, page_number)
        if not cache_path:
            return
        try:
            with open(cache_path, "w", encoding="utf-8") as f:
                f.write(text)
        except Exception:
            pass

    def _build_document_key(self, pdf_path: str) -> str:
        hasher = hashlib.sha256()
        try:
            with open(pdf_path, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    if not chunk:
                        break
                    hasher.update(chunk)
        except Exception:
            # Fallback to filename-based key if hashing fails
            return sanitize_filename(os.path.splitext(os.path.basename(pdf_path))[0])
        return hasher.hexdigest()

