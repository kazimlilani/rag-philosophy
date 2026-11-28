"""Fast retrieval checks against the golden dataset. No judge LLM, runs in seconds.

These catch most regressions from changes to extraction, chunking, embeddings or the index
before running the slow DeepEval suite.

Run:  uv run pytest tests/test_retrieval.py -v
"""
import pytest

from golden import case_ids, load_golden
from rag_philosophy.answer import MAX_DISTANCE, TOP_K
from rag_philosophy.search import search

IN_BOOK = load_golden(("in_book",))
OFF_TOPIC = load_golden(("off_topic",))


def overlaps(meta: dict, pages: list[int]) -> bool:
    return any(meta["page_start"] <= p <= meta["page_end"] for p in pages)


@pytest.mark.parametrize("case", IN_BOOK, ids=case_ids(IN_BOOK))
def test_expected_page_is_retrieved(case):
    """Hit@k: at least one of the top-k chunks covers an expected page."""
    hits = search(case["question"], k=TOP_K)
    found = [h["meta"]["page_start"] for h in hits]
    assert any(overlaps(h["meta"], case["expected_pages"]) for h in hits), (
        f"expected pages {case['expected_pages']} not in top {TOP_K}; got pages {found}"
    )


@pytest.mark.parametrize("case", IN_BOOK, ids=case_ids(IN_BOOK))
def test_in_book_question_passes_guardrail(case):
    """Real questions must not be refused by the distance guardrail."""
    best = search(case["question"], k=1)[0]["distance"]
    assert best <= MAX_DISTANCE, f"best distance {best:.3f} > {MAX_DISTANCE}: would be wrongly refused"


@pytest.mark.parametrize("case", OFF_TOPIC, ids=case_ids(OFF_TOPIC))
def test_off_topic_question_is_blocked(case):
    best = search(case["question"], k=1)[0]["distance"]
    assert best > MAX_DISTANCE, f"best distance {best:.3f} <= {MAX_DISTANCE}: would reach the LLM"
