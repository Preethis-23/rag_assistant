# Rag Assist (Offline RAG MVP)

Secure, offline, local-first Retrieval-Augmented Generation (RAG) app.

## What this is
- Ingests local documents: PDF, DOCX, TXT
- Builds a local vector index (no cloud)
- Answers questions strictly from retrieved passages + citations
- Learns from feedback by adjusting retrieval/ranking weights (no LLM retraining)

## Quickstart (Windows)

### 1) Create a virtualenv + install deps
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2) Provide local models (required)
This MVP is **offline** and does not download models.

You must provide:

Configure via environment variables:
```powershell
$env:RAGASSIST_LLM_GGUF = "C:\models\your-llm.gguf"
$env:RAGASSIST_EMBED_MODEL = "C:\models\bge-small-en-v1.5"  # folder containing config.json, etc.
```

### Optional: let Rag Assist download the embedding model once
If your org allows it, you can provision the embedding model via Hugging Face (one-time), then run fully offline.

```powershell
.\.venv\Scripts\python scripts\download_models.py
```

This downloads `BAAI/bge-small-en-v1.5` into `.ragassist/models/` and writes `.ragassist/settings.json`.

### Where to get a GGUF LLM
Rag Assist uses `llama-cpp-python`, which loads **GGUF** model files.

You can obtain GGUF models from the Hugging Face Model Hub by searching for:
- "GGUF" + your desired base model (e.g., "Mistral 7B Instruct GGUF", "Llama 3.1 8B Instruct GGUF", "Qwen2.5 7B Instruct GGUF")

After downloading a `.gguf` file, set it in the app sidebar (Setup) or via `RAGASSIST_LLM_GGUF`.

### 3) Run the app
```powershell
streamlit run app\streamlit_app.py
```

## GPU acceleration (Windows / NVIDIA)

By default, `llama-cpp-python` installed from PyPI is often **CPU-only** on Windows.
To use an NVIDIA GPU (e.g., RTX 3050) for much faster generation, install a CUDA-enabled wheel and ensure CUDA runtime DLLs are available.

### Option A (recommended): pip-provided CUDA DLLs + CUDA wheel
```powershell
.\.venv\Scripts\Activate.ps1

# 1) CUDA runtime DLLs (so llama.dll can load)
pip install -U nvidia-cublas-cu12 nvidia-cuda-runtime-cu12

# 2) Install CUDA-enabled llama-cpp-python (cu121 wheels work fine with recent drivers)
pip uninstall -y llama-cpp-python
pip install --upgrade --force-reinstall --no-cache-dir llama-cpp-python==0.2.90 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121
```

### Option B: install the CUDA Toolkit
Install the NVIDIA CUDA Toolkit and ensure `CUDA_PATH` and the CUDA `bin` folder are on your `PATH`.

### Configure GPU offload
- In the Streamlit sidebar (Performance): set **LLM GPU layers** to `-1` (try full offload). If you hit out-of-memory errors, reduce to `40`, `28`, etc.
- Or via env var: `RAGASSIST_LLM_N_GPU_LAYERS=-1`

### Verify it's using GPU
The chat UI shows a debug caption like:
`4.44s • 35.2 tok/s • 156 tok • gpu_layers=-1 • gpu_offload=yes`

## Notes
- Index and metadata live under `.ragassist/` in the workspace by default.
- No network calls are made by the app code.

## Repo layout
- `ragassist/` core library
- `app/` Streamlit UI
- `scripts/` helper CLI scripts

