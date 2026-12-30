# rag-philosophy

A local, privacy-first RAG app over Bertrand Russell's *A History of Western Philosophy*,
plus a QA automation and evaluation suite (DeepEval, with RAGAS and Promptfoo trials).
Embeddings run locally (ONNX MiniLM, or optional Ollama `mxbai-embed-large`); answer
generation for the teaching demo uses OpenRouter's free model router by default. Local
Ollama answering remains available as an explicit option, and the evaluation suite still
supports local and cloud judges.

See [CLAUDE.md](CLAUDE.md) for the pipeline, the test suites, the evaluation settings and the
known issues.

## The book is not in this repository

The book is under copyright, so `data/` (the PDF, the processed chunks and the ChromaDB index)
is not published. To run the project:

1. Put your own copy of the PDF at `data/history-of-western-philosophy.pdf`.
2. Pull the models: `ollama pull mxbai-embed-large`, `ollama pull qwen3.5:0.8b`, `ollama pull qwen3:8b`.
3. Build the index, in order:

```
uv sync
uv run python -m rag_philosophy.extract
uv run python -m rag_philosophy.chunk
uv run python -m rag_philosophy.index
```

4. Ask a question: `uv run python -m rag_philosophy.answer`.

## Interactive teaching demo

`src/rag_philosophy/web.py` serves a step-by-step RAG classroom page at
`http://127.0.0.1:8501`. Each question runs the real pipeline and streams its actual stages:
query, ONNX query embedding, ChromaDB cosine search, retrieved passages, distance guardrail,
prompt augmentation, LLM generation, and final citations.

On this Windows PC (no `uv` installed):

```powershell
.\.venv\Scripts\python.exe -m rag_philosophy.web
```

Configure `.env` (gitignored; never put keys in the page):

```dotenv
RAG_EMBED_BACKEND=onnx
RAG_LLM_PROVIDER=openrouter
RAG_MODEL=openrouter/free
OPENROUTER_API_KEY=your_free_key_from_openrouter
```

- Embeddings stay local: `all-MiniLM-L6-v2` ONNX, 384 dimensions, existing 2,044-vector index.
- Default answer provider: OpenRouter free router (`openrouter/free`). Only `openrouter/free`
  and `:free` models are accepted; paid models are rejected and never used as fallback.
- If the key is missing, rate-limited, timed out, or the API fails, the page shows a clear
  error after the retrieval stages. It never silently starts local Ollama.
- Local Ollama `qwen3:1.7b` is available in the dropdown only as an explicit optional choice.
- Request timeout: `RAG_LLM_TIMEOUT` (default 60 s); max output: `RAG_MAX_TOKENS` (default 1024).

Teaching/API tests (no hosted calls needed):

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_llm.py tests/test_teaching.py
```

## Tests

```
uv run pytest tests/test_extract.py tests/test_chunk.py tests/test_retrieval.py
```

These are fast and need no judge, but they need the PDF and the index from the steps above.
The DeepEval suite in `tests/eval/` is slow (about 15 minutes per case with the local judge).
