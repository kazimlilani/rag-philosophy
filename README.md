# rag-philosophy

A local, privacy-first RAG app over Bertrand Russell's *A History of Western Philosophy*,
plus a QA automation and evaluation suite (DeepEval, with RAGAS and Promptfoo trials).
Everything runs locally with [Ollama](https://ollama.com); no cloud API is needed except
for the optional cloud judges.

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

## Tests

```
uv run pytest tests/test_extract.py tests/test_chunk.py tests/test_retrieval.py
```

These are fast and need no judge, but they need the PDF and the index from the steps above.
The DeepEval suite in `tests/eval/` is slow (about 15 minutes per case with the local judge).
