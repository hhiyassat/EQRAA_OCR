## OCR ADK Pipeline

This directory contains a self–contained version of the ADK‑based OCR and field
extraction pipeline that was previously nested under
`extraction_agents_res_from_ocr/adk_project`. Everything needed to run the
pipeline (agents, prompts, processors, config, model server helpers, assets and
templates) now lives directly under `ocr_adk_based/`, so it can be used
independently of the rest of the repository.

### Directory layout

- `adk_project/` – Google ADK orchestration layer (agents, tools, orchestrator,
  PDF assets, pipeline entrypoint).
- `config.py` – Runtime configuration and defaults (model name, device,
  template/material paths, retries, etc.).
- `DATA.json` – Default extraction template consumed by the pipeline.
- `processors/` – OCR post-processing utilities (`text_processor`,
  `post_process`).
- `prompts.py` – Prompt templates for the extraction/validator agents.
- `server/` – Optional HTTP model server used when `USE_MODEL_SERVER=true`.
- `utils.py` – Common helpers for template loading, JSON handling, etc.

### Requirements

Create a virtual environment (Python ≥3.10) and install the dependencies:

```bash
pip install google-adk google-genai transformers \"qwen-vl-utils\" \
    torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124 \
    pymupdf pillow requests json-repair
```

Adjust the PyTorch wheel URL to match your CUDA setup or use the CPU wheels if
you only plan to run the HTTP model server.

### Running the pipeline

1. **Start the model server (optional but recommended).**
   ```bash
   cd ocr_adk_based/server
   ./start_model_server.sh
   ```
   The ADK model wrapper will connect to `MODEL_SERVER_URL` (defaults to
   `http://localhost:5000`). Set `USE_MODEL_SERVER=false` to load the Qwen VL
   model locally inside the pipeline instead.

2. **Launch the ADK extraction pipeline.**
   ```bash
   cd ocr_adk_based
   python adk_project/main_adk.py
   ```
   The script runs two agents sequentially (OCR then extraction/validation) and
   writes the structured JSON output to `adk_project/data/<company>_adk_<date>.json`.

### Configuration

All tunables live in `config.py` and can be overridden via environment
variables:

- `TEMPLATE_PATH` – Path to the extraction template (defaults to `DATA.json`).
- `PDF_INPUT_PATH` – Source PDF to process (defaults to the sample PDF under
  `adk_project/assets/`).
- `OUT_DIR` – Directory for the final JSON exports (defaults to
  `adk_project/data/`).
- `MODEL_NAME`, `DEVICE`, `DTYPE`, `MAX_NEW_TOKENS`, `RETRIES`, `SLEEP_RETRY`,
  `CONTEXT_WORDS` – Model/runtime controls.
- `USE_MODEL_SERVER`, `MODEL_SERVER_URL` – Toggle and configure the optional
  HTTP model server.
- `MAX_OCR_PAGES`, `OCR_RENDER_DPI`, `OCR_CONCURRENCY`, `OCR_USE_CACHE` – Control
  the OCR phase (page cap, render quality, parallelism, and per-page caching,
  keyed by the PDF content hash so renaming files keeps cache hits intact).

### Outputs

During an OCR run the raw transcription is saved under
`adk_project/data/ocr_output/*.EXACT_LAYOUT.qwen.txt`. The structured extraction
results are emitted as JSON files alongside per-field diagnostics stored in the
state manager.

Refer to the inline docstrings inside the `adk_project/adk_agents` package for
additional details on each agent’s responsibilities.

# EQRAA_OCR
# EQRAA_OCR
