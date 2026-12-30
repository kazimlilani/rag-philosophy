"""Step 3d: Semantic search over the indexed book (retrieval only, no LLM yet).

Run:  uv run python -m rag_philosophy.search "What does Russell say about Pythagoras and mathematics?"
"""
import sys
import time
from collections.abc import Callable

from rag_philosophy.store import (
    COLLECTION,
    EMBED_BACKEND,
    EMBED_MODEL,
    embed_query,
    get_collection,
)


def cite(meta: dict) -> str:
    """Human-readable source, e.g. 'CHAPTER III Pythagoras, p. 33' or 'pp. 33-34'."""
    start, end = meta["page_start"], meta["page_end"]
    if start < 0:
        pages = "front matter"
    elif start == end:
        pages = f"p. {start}"
    else:
        pages = f"pp. {start}-{end}"
    if meta["page_inferred"]:
        pages = "≈" + pages  # page number computed, not printed in the PDF
    return f"{meta['chapter']}, {pages}"


def search_with_trace(
    question: str,
    k: int = 5,
    on_embedding: Callable[[list[float], float], None] | None = None,
) -> dict:
    """Embed the question and query ChromaDB, returning hits plus real timing/vector data.

    `search()` and the teaching UI both use this single implementation, so what students
    see is the actual retrieval path, not a re-enactment.
    """
    collection = get_collection()
    collection_count = collection.count()

    t0 = time.perf_counter()
    vector = embed_query(question)
    t1 = time.perf_counter()
    embed_ms = round((t1 - t0) * 1000, 1)
    if on_embedding is not None:
        on_embedding(vector, embed_ms)

    result = collection.query(query_embeddings=[vector], n_results=k)
    t2 = time.perf_counter()
    hits = [
        {"id": id_, "text": doc, "meta": meta, "distance": float(dist)}
        for id_, doc, meta, dist in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]
    return {
        "hits": hits,
        "query_vector": vector,
        "embedding_model": EMBED_MODEL,
        "embedding_backend": EMBED_BACKEND,
        "dimensions": len(vector),
        "collection": COLLECTION,
        "collection_count": collection_count,
        "embed_ms": embed_ms,
        "search_ms": round((t2 - t1) * 1000, 1),
    }


def search(question: str, k: int = 5) -> list[dict]:
    return search_with_trace(question, k=k)["hits"]


def main() -> None:
    question = " ".join(sys.argv[1:]) or "What does Russell say about Pythagoras and mathematics?"
    start = time.time()
    hits = search(question)
    elapsed = time.time() - start

    print(f"Q: {question}\n")
    for rank, h in enumerate(hits, 1):
        print(f"{rank}. [{h['id']}] {cite(h['meta'])}   distance={h['distance']:.3f}")
        print(f"   {h['text'][:220]}...\n")
    print(f"retrieved {len(hits)} chunks in {elapsed * 1000:.0f} ms")


if __name__ == "__main__":
    main()
