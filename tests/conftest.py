"""Shared pytest setup. pytest loads this file automatically before any test."""
import os

# Must be set before deepeval is imported: keeps DeepEval from sending usage telemetry.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")

import pytest  # noqa: E402

from deepeval.models import DeepEvalBaseLLM  # noqa: E402

from rag_philosophy.judge import make_judge  # noqa: E402


@pytest.fixture(scope="session")
def judge() -> DeepEvalBaseLLM:
    """One judge model shared by every evaluation test in the run (chosen by RAG_JUDGE)."""
    return make_judge()
