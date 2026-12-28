"""Shared settings and helpers for the vector store (ChromaDB) and embeddings (Ollama).

Every other module imports from here, so changing the embedding model or collection name
happens in exactly one place (useful later for regression tests across models).
"""
import os
from pathlib import Path

import chromadb
import ollama


def _load_dotenv() -> None:
    """Load simple KEY=VALUE lines from the project's .env (gitignored), if present."""
    path = Path(__file__).resolve().parents[2] / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()

# Override without editing code:  RAG_LLM=qwen3.5:9b uv run python -m rag_philosophy.answer "..."
LLM_MODEL = os.environ.get("RAG_LLM", "qwen3.5:0.8b")
# Embedding backend: "ollama" (mxbai-embed-large) or "onnx" (all-MiniLM-L6-v2, local CPU,
# no Ollama server needed and no download at query time once cached).
EMBED_BACKEND = os.environ.get("RAG_EMBED_BACKEND", "ollama")
EMBED_MODEL = (
    os.environ.get("RAG_EMBED_MODEL", "mxbai-embed-large")
    if EMBED_BACKEND == "ollama"
    else "all-MiniLM-L6-v2 (onnx)"
)
# mxbai-embed-large was trained with this instruction on queries (not on documents).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

CHROMA_PATH = Path("data/chroma")
# Each experiment variant gets its own collection so the baseline index is never overwritten.
COLLECTION = os.environ.get("RAG_COLLECTION", "russell_hwp")


def embed(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts with the configured backend."""
    if EMBED_BACKEND == "onnx":
        from rag_philosophy.local_embed import embed_texts

        return embed_texts(texts)
    return ollama.embed(model=EMBED_MODEL, input=texts)["embeddings"]


def embed_query(question: str) -> list[float]:
    if EMBED_BACKEND == "onnx":
        return embed([question])[0]  # MiniLM is symmetric: no query prefix
    return embed([QUERY_PREFIX + question])[0]


def get_collection(reset: bool = False) -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    if reset and COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    # cosine distance: 0 = same direction (same meaning), 2 = opposite
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
