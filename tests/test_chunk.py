"""Unit tests for chunk.py: no lost text, quotes kept, sizes and chapter boundaries respected.

Builds chunks in memory from data/processed/segments.jsonl (run extract.py first).

Run:  uv run pytest tests/test_chunk.py -v
"""
import json
from collections import defaultdict
from pathlib import Path

import pytest

from rag_philosophy.chunk import CHUNK_SIZE, OVERLAP, Sentence, build_chunks, chunk_sentences, split_sentences

SEGMENTS = Path("data/processed/segments.jsonl")


@pytest.fixture(scope="module")
def segments():
    return [json.loads(line) for line in SEGMENTS.open()]


@pytest.fixture(scope="module")
def chunks(segments):
    return build_chunks(segments)


# --- split_sentences(): pure function -------------------------------------------------

def seg(text):
    return {"text": text, "printed_page": 1, "page_inferred": False}


def test_split_keeps_closing_quote():
    # Regression: the splitter used to swallow the quote after "theory."
    parts = [s.text for s in split_sentences(seg('the word "theory." This was originally'))]
    assert parts == ['the word "theory."', "This was originally"]


def test_split_on_question_and_exclamation():
    parts = [s.text for s in split_sentences(seg("Is it true? Yes! It is."))]
    assert parts == ["Is it true?", "Yes!", "It is."]


def test_split_ignores_lowercase_after_period():
    # "e.g. the" must not be split: the next word is lowercase
    assert len(split_sentences(seg("Some, e.g. the Stoics, disagreed."))) == 1


# --- chunk_sentences(): packing and overlap --------------------------------------------

def test_packing_respects_size_and_overlaps():
    sentences = [Sentence("x" * 300 + ".", 1, False) for _ in range(10)]
    groups = chunk_sentences(sentences)
    sizes = [sum(len(s.text) + 1 for s in g) for g in groups]
    assert all(size <= CHUNK_SIZE + 1 for size in sizes)
    # consecutive chunks share their boundary sentence (overlap)
    for prev, nxt in zip(groups, groups[1:]):
        assert prev[-1] is nxt[0] or len(prev[-1].text) > OVERLAP


# --- build_chunks(): properties over the whole book ------------------------------------

def test_no_body_sentence_is_lost(chunks, segments):
    all_text = "\n".join(c["text"] if isinstance(c, dict) else c.text for c in chunks)
    missing = [
        s.text
        for segment in segments
        if segment["kind"] == "body"
        for s in split_sentences(segment)
        if s.text not in all_text
    ]
    assert not missing, f"{len(missing)} sentences missing, e.g. {missing[:3]}"


def test_quotes_survive_chunking(chunks):
    texts = [c.text for c in chunks]
    assert any('"theory." This was originally an Orphic word' in t for t in texts)


def test_chunk_sizes(chunks):
    body = [c for c in chunks if c.kind == "body"]
    too_big = [c.id for c in body if len(c.text) > CHUNK_SIZE]
    assert not too_big, f"chunks over {CHUNK_SIZE} chars: {too_big[:5]}"


def test_chunks_stay_inside_their_chapter(chunks, segments):
    """A chunk's page range must lie within the page range of the chapter it is labelled with."""
    span = defaultdict(lambda: [10**6, -1])
    for s in segments:
        if s["printed_page"] is not None:
            lo_hi = span[s["chapter"]]
            lo_hi[0] = min(lo_hi[0], s["printed_page"])
            lo_hi[1] = max(lo_hi[1], s["printed_page"])
    outside = [
        c.id for c in chunks
        if c.page_start is not None
        and not (span[c.chapter][0] <= c.page_start <= c.page_end <= span[c.chapter][1])
    ]
    assert not outside, f"chunks outside their chapter's pages: {outside[:5]}"


def test_every_chunk_has_citation_metadata(chunks):
    body = [c for c in chunks if c.kind == "body"]
    assert all(c.chapter for c in body)
    numbered = [c for c in body if c.page_start is not None]
    assert all(c.page_start <= c.page_end for c in numbered)
    assert len(numbered) / len(body) > 0.95, "almost all chunks should have printed pages"


def test_embed_text_starts_with_chapter(chunks):
    c = next(c for c in chunks if c.chapter == "CHAPTER III Pythagoras")
    assert c.embed_text.startswith("CHAPTER III Pythagoras\n\n")
