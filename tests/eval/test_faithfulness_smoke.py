"""Step 5.1 smoke test: does DeepEval + the local judge work end to end?

For each question we run the real RAG pipeline, then ask DeepEval's FaithfulnessMetric
whether every claim in the answer is supported by the retrieved passages.

Run:  uv run pytest tests/eval/test_faithfulness_smoke.py -s
"""
import pytest
from deepeval.metrics import FaithfulnessMetric
from deepeval.test_case import LLMTestCase

from rag_philosophy.answer import answer
from rag_philosophy.judge import STRICT_FAITHFULNESS

QUESTIONS = [
    "What is Kant's categorical imperative?",
    "Why did Socrates refuse to escape from prison?",
]


@pytest.mark.parametrize("question", QUESTIONS)
def test_answer_is_faithful(question, judge):
    result = answer(question)
    test_case = LLMTestCase(
        input=question,
        actual_output=result.text,
        retrieval_context=[hit["text"] for hit in result.sources],
    )
    metric = FaithfulnessMetric(
        threshold=0.8,  # at least 80% of the answer's claims must be supported by the passages
        model=judge,
        include_reason=True,
        async_mode=False,  # one judge call at a time: predictable memory use on 16 GB
        penalize_ambiguous_claims=STRICT_FAITHFULNESS,
    )
    metric.measure(test_case)
    mode = ", strict" if STRICT_FAITHFULNESS else ""
    print(f"\nQ: {question}\nA: {result.text}\n"
          f"Faithfulness = {metric.score:.2f} (threshold {metric.threshold}{mode})\nReason: {metric.reason}\n")
    assert metric.is_successful(), f"Faithfulness {metric.score:.2f} < {metric.threshold}: {metric.reason}"
