"""Step 3c: Group page-tagged segments into retrieval-sized chunks.

Input:  data/processed/segments.jsonl  (from extract.py)
Output: data/processed/chunks.jsonl, one chunk per line:

    {"id": "c00123", "chapter": "CHAPTER III Pythagoras", "part": "Part I. The Pre-Socratics",
     "page_start": 33, "page_end": 34, "page_inferred": false, "kind": "body",
     "text": "...", "embed_text": "CHAPTER III Pythagoras\n\n..."}

Rules:
  - chunks are ~CHUNK_SIZE characters, built from whole sentences
  - consecutive chunks share ~OVERLAP characters (the last sentence or two)
  - a chunk never crosses a chapter boundary
  - every sentence remembers its printed page, so a chunk knows its page range

Run:  uv run python -m rag_philosophy.chunk
"""
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from itertools import groupby
from pathlib import Path

CHUNK_SIZE = int(os.environ.get("RAG_CHUNK_SIZE", "1200"))  # target characters per chunk
OVERLAP = int(os.environ.get("RAG_CHUNK_OVERLAP", "200"))  # repeated from the previous chunk
MIN_FOOTNOTE_CHARS = 120  # shorter footnotes are bare references ("* Op. cit., p. 108.")

# Sentence boundary: whitespace after end punctuation (or after punctuation + closing quote),
# before a capital/quote/bracket. Only the whitespace is consumed, so quotes stay in the text.
SENTENCE_END = re.compile(r'(?:(?<=[.!?])|(?<=[.!?]["\']))\s+(?=[A-Z"\'(*])|\n+')


@dataclass
class Sentence:
    text: str
    page: int | None
    inferred: bool


@dataclass
class Chunk:
    id: str
    chapter: str | None
    part: str | None
    page_start: int | None
    page_end: int | None
    page_inferred: bool
    kind: str
    text: str
    embed_text: str


def split_sentences(segment: dict) -> list[Sentence]:
    parts = [p.strip() for p in SENTENCE_END.split(segment["text"]) if p and p.strip()]
    return [Sentence(p, segment["printed_page"], segment["page_inferred"]) for p in parts]


def make_chunk(n: int, sentences: list[Sentence], chapter, part, kind) -> Chunk:
    pages = [s.page for s in sentences if s.page is not None]
    text = " ".join(s.text for s in sentences)
    return Chunk(
        id=f"c{n:05d}",
        chapter=chapter,
        part=part,
        page_start=min(pages) if pages else None,
        page_end=max(pages) if pages else None,
        page_inferred=any(s.inferred for s in sentences),
        kind=kind,
        text=text,
        embed_text=f"{chapter}\n\n{text}" if chapter else text,
    )


def chunk_sentences(sentences: list[Sentence]) -> list[list[Sentence]]:
    """Greedy packing: add sentences until CHUNK_SIZE, then start the next chunk with
    the trailing sentences of the previous one (up to OVERLAP characters)."""
    groups: list[list[Sentence]] = []
    current: list[Sentence] = []
    size = 0
    for s in sentences:
        if current and size + len(s.text) > CHUNK_SIZE:
            groups.append(current)
            tail: list[Sentence] = []
            tail_size = 0
            for prev in reversed(current):
                if tail_size + len(prev.text) > OVERLAP:
                    break
                tail.insert(0, prev)
                tail_size += len(prev.text) + 1
            current, size = tail, tail_size
        current.append(s)
        size += len(s.text) + 1
    if current:
        groups.append(current)
    return groups


def build_chunks(segments: list[dict]) -> list[Chunk]:
    chunks: list[Chunk] = []
    body = [s for s in segments if s["kind"] == "body"]

    # groupby on consecutive segments keeps chapters intact and in book order.
    for (part, chapter), segs in groupby(body, key=lambda s: (s["part"], s["chapter"])):
        sentences = [sent for seg in segs for sent in split_sentences(seg)]
        for group in chunk_sentences(sentences):
            chunks.append(make_chunk(len(chunks), group, chapter, part, "body"))

    for seg in segments:
        if seg["kind"] == "footnote" and len(seg["text"]) >= MIN_FOOTNOTE_CHARS:
            sents = split_sentences(seg)
            chunks.append(make_chunk(len(chunks), sents, seg["chapter"], seg["part"], "footnote"))
    return chunks


def main() -> None:
    in_path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/processed/segments.jsonl")
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else in_path.with_name("chunks.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    segments = [json.loads(line) for line in in_path.open()]

    chunks = build_chunks(segments)
    with out_path.open("w") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")

    sizes = sorted(len(c.text) for c in chunks if c.kind == "body")
    print(f"chunks: {len(chunks)}  (body {len(sizes)}, footnotes {len(chunks) - len(sizes)})")
    print(f"body chunk size (chars): min {sizes[0]}, median {sizes[len(sizes) // 2]}, max {sizes[-1]}")
    print(f"chunks spanning 2+ pages: {sum(1 for c in chunks if c.page_start != c.page_end)}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
