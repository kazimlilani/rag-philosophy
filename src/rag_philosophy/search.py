"""Step 3d: Semantic search over the indexed book (retrieval only, no LLM yet).

Run:  uv run python -m rag_philosophy.search "What does Russell say about Pythagoras and mathematics?"
"""
import sys
import time

from rag_philosophy.store import embed_query, get_collection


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


def search(question: str, k: int = 5) -> list[dict]:
    collection = get_collection()
    result = collection.query(query_embeddings=[embed_query(question)], n_results=k)
    return [
        {"id": id_, "text": doc, "meta": meta, "distance": dist}
        for id_, doc, meta, dist in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]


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
