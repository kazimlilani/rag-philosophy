"""Step 3d: Embed all chunks and store them in ChromaDB.

Input:  data/processed/chunks.jsonl  (from chunk.py)
Output: data/chroma/  (persistent ChromaDB folder)

Rebuilds the collection from scratch each run, so the index always matches chunks.jsonl.

Run:  uv run python -m rag_philosophy.index
"""
import json
import sys
import time
from pathlib import Path

from tqdm import tqdm

from rag_philosophy.store import COLLECTION, EMBED_MODEL, embed, get_collection

BATCH_SIZE = 32  # chunks per Ollama request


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
    collection = get_collection(reset=True)

    start = time.time()
    for i in tqdm(range(0, len(chunks), BATCH_SIZE), desc=f"embedding with {EMBED_MODEL}", unit="batch"):
        batch = chunks[i : i + BATCH_SIZE]
        collection.add(
            ids=[c["id"] for c in batch],
            embeddings=embed([c["embed_text"] for c in batch]),
            documents=[c["text"] for c in batch],  # what the LLM will read and quote
            metadatas=[metadata(c) for c in batch],
        )
    print(f"indexed {collection.count()} chunks into collection '{COLLECTION}' in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
