"""Step 3d: Embed all chunks and store them in ChromaDB.

Input:  data/processed/chunks.jsonl  (from chunk.py)
Output: data/chroma/  (persistent ChromaDB folder)

Rebuilds the collection from scratch each run, so the index always matches chunks.jsonl.
Set RAG_RESUME_INDEX=1 to keep existing chunks and only embed the missing ones (useful if a
long CPU-only run is interrupted). Failed embedding batches (e.g. the Ollama server restarting
mid-run) are retried with backoff.

Run:  uv run python -m rag_philosophy.index
"""
import json
import os
import sys
import time
from pathlib import Path

from tqdm import tqdm

from rag_philosophy.store import COLLECTION, EMBED_MODEL, embed, get_collection

BATCH_SIZE = int(os.environ.get("RAG_EMBED_BATCH", "32"))  # chunks per Ollama request
RESUME = os.environ.get("RAG_RESUME_INDEX") == "1"
RETRIES = int(os.environ.get("RAG_EMBED_RETRIES", "6"))


def embed_with_retry(texts: list[str]) -> list[list[float]]:
    """Call Ollama; if the connection drops or the server restarts, wait and retry."""
    delay = 3
    for attempt in range(1, RETRIES + 1):
        try:
            return embed(texts)
        except Exception as e:
            if attempt == RETRIES:
                raise
            print(f"\n  embedding failed ({type(e).__name__}: {e}); retry {attempt}/{RETRIES - 1} in {delay}s")
            time.sleep(delay)
            delay = min(delay * 2, 60)
    raise RuntimeError("unreachable")


def metadata(chunk: dict) -> dict:
    # ChromaDB metadata values must be str/int/float/bool (no None), so use -1 / "" for missing.
    return {
        "chapter": chunk["chapter"] or "",
        "part": chunk["part"] or "",
        "page_start": chunk["page_start"] if chunk["page_start"] is not None else -1,
        "page_end": chunk["page_end"] if chunk["page_end"] is not None else -1,
        "page_inferred": chunk["page_inferred"],
        "kind": chunk["kind"],
    }


def main() -> None:
    in_path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/processed/chunks.jsonl")
    chunks = [json.loads(line) for line in in_path.open()]
    collection = get_collection(reset=not RESUME)
    if RESUME:
        done = set(collection.get()["ids"])
        todo = [c for c in chunks if c["id"] not in done]
        print(f"resuming: {len(done)} chunks already indexed, {len(todo)} to go")
    else:
        todo = chunks

    start = time.time()
    for i in tqdm(range(0, len(todo), BATCH_SIZE), desc=f"embedding with {EMBED_MODEL}", unit="batch"):
        batch = todo[i : i + BATCH_SIZE]
        collection.add(
            ids=[c["id"] for c in batch],
            embeddings=embed_with_retry([c["embed_text"] for c in batch]),
            documents=[c["text"] for c in batch],  # what the LLM will read and quote
            metadatas=[metadata(c) for c in batch],
        )
    print(f"indexed {collection.count()} chunks into collection '{COLLECTION}' in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
