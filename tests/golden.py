"""Loads the golden dataset: questions with answers and pages written from the book itself.

Case types:
  in_book      the book answers it; expected_pages say where
  not_in_book  sounds philosophical, but the book doesn't answer it: the LLM must refuse
  off_topic    unrelated to the book: the retrieval guardrail must refuse before the LLM
"""
import json
from pathlib import Path

GOLDEN_PATH = Path(__file__).parent / "data" / "golden.jsonl"


def load_golden(types: tuple[str, ...] | None = None) -> list[dict]:
    cases = [json.loads(line) for line in GOLDEN_PATH.open() if line.strip()]
    return [c for c in cases if types is None or c["type"] in types]


def case_ids(cases: list[dict]) -> list[str]:
    """Readable pytest names, e.g. test_retrieval[kant-categorical-imperative]."""
    return [c["id"] for c in cases]
