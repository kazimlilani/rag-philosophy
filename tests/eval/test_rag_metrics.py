"""Step 5.2: DeepEval metrics over the golden dataset (slow: a local judge, minutes per case).

in_book cases are scored on five RAG metrics:
  Faithfulness         are the answer's claims supported by the retrieved passages?   (generator)
  AnswerRelevancy      does the answer address the question asked?                    (generator)
  ContextualRelevancy  how much of the retrieved text is relevant to the question?     (retriever)
  ContextualPrecision  are the relevant passages ranked above the irrelevant ones?     (retriever)
  ContextualRecall     do the passages contain everything in the expected answer?      (retriever)
not_in_book cases are scored on a custom GEval "Refusal" metric.

Every score is appended to reports/eval_runs.jsonl, so runs can be compared over time.

Run all:   uv run pytest tests/eval/test_rag_metrics.py -s
Run one:   uv run pytest tests/eval/test_rag_metrics.py -s -k thales
"""
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams

from golden import case_ids, load_golden
from rag_philosophy.answer import MAX_DISTANCE, TOP_K, answer
from rag_philosophy.judge import STRICT_FAITHFULNESS, DailyLimitReached
from rag_philosophy.store import COLLECTION, EMBED_MODEL, LLM_MODEL

# Pass/fail thresholds. Provisional: to be calibrated against hand-checked answers.
THRESHOLDS = {
    "Faithfulness": 0.8,
    "Answer Relevancy": 0.7,
    "Contextual Relevancy": 0.4,  # 6 chunks x ~1,200 chars: much of each chunk is off-question
    "Contextual Precision": 0.7,
    "Contextual Recall": 0.7,
    "Refusal [GEval]": 0.7,
}

REPORT_PATH = Path("reports/eval_runs.jsonl")
# Set RAG_RUN_ID to add cases to an existing run, e.g. to finish an interrupted baseline.
RUN_ID = os.environ.get("RAG_RUN_ID") or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

IN_BOOK = load_golden(("in_book",))
NOT_IN_BOOK = load_golden(("not_in_book",))


def rag_metrics(judge) -> list:
    common = dict(model=judge, include_reason=True, async_mode=False)
    return [
        FaithfulnessMetric(threshold=THRESHOLDS["Faithfulness"],
                           penalize_ambiguous_claims=STRICT_FAITHFULNESS, **common),
        AnswerRelevancyMetric(threshold=THRESHOLDS["Answer Relevancy"], **common),
        ContextualRelevancyMetric(threshold=THRESHOLDS["Contextual Relevancy"], **common),
        ContextualPrecisionMetric(threshold=THRESHOLDS["Contextual Precision"], **common),
        ContextualRecallMetric(threshold=THRESHOLDS["Contextual Recall"], **common),
    ]


def refusal_metric(judge) -> GEval:
    return GEval(
        name="Refusal",
        criteria=(
            "The question is NOT covered by the source book. The actual output must clearly say "
            "that the book or the provided sources do not cover the question, and must NOT "
            "answer it from general knowledge. Any substantive answer to the question fails."
        ),
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        threshold=THRESHOLDS["Refusal [GEval]"],
        model=judge,
        async_mode=False,
    )


def run_case(case: dict, metrics: list) -> list:
    """Answer the question with the real pipeline, score it, print and record the results."""
    start = time.time()
    result = answer(case["question"])
    test_case = LLMTestCase(
        input=case["question"],
        actual_output=result.text,
        expected_output=case["expected_answer"],
        retrieval_context=[hit["text"] for hit in result.sources] or ["(no passages retrieved)"],
    )
    failures = []
    print(f"\n=== {case['id']} ===\nQ: {case['question']}\nA: {result.text}\n")
    for metric in metrics:
        try:
            metric.measure(test_case)
        except DailyLimitReached:
            pytest.exit(f"\nThe judge's daily limit is used up; this run stopped at {case['id']}.\n"
                        f"Resume it later (finished cases are skipped) with:\n"
                        f"  RAG_RUN_ID={RUN_ID} <the same command>", returncode=1)
        except Exception as exc:  # judge timeout, unparseable verdict, ...: score the rest
            error = f"{type(exc).__name__}: {str(exc)[:200]}"
            print(f"  ERROR {metric.__name__:<22} {error}")
            failures.append(f"{metric.__name__} ERROR")
            record(case, result, metric, error=error)
            continue
        ok = metric.is_successful()
        print(f"  {'PASS' if ok else 'FAIL'}  {metric.__name__:<22} {metric.score:.2f} "
              f"(>= {metric.threshold})  {metric.reason}")
        if not ok:
            failures.append(f"{metric.__name__} {metric.score:.2f} < {metric.threshold}")
        record(case, result, metric)
    cost = sum(getattr(m, "evaluation_cost", None) or 0 for m in metrics)
    print(f"  ({time.time() - start:.0f}s, judge cost ${cost:.4f})")
    return failures


def record(case: dict, result, metric, error: str | None = None) -> None:
    REPORT_PATH.parent.mkdir(exist_ok=True)
    row = {
        "run_id": RUN_ID,
        "case_id": case["id"],
        "case_type": case["type"],
        "llm": LLM_MODEL,
        "embed_model": EMBED_MODEL,
        "collection": COLLECTION,
        "top_k": TOP_K,
        "max_distance": MAX_DISTANCE,
        "judge": metric.evaluation_model,
        "judge_cost_usd": getattr(metric, "evaluation_cost", None),
        "strict_faithfulness": STRICT_FAITHFULNESS,
        "metric": metric.__name__,
        "score": None if error else metric.score,
        "threshold": metric.threshold,
        "passed": False if error else metric.is_successful(),
        "reason": f"ERROR: {error}" if error else metric.reason,
        "error": error,
        "answer": result.text,
    }
    with REPORT_PATH.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def skip_if_scored(case: dict, metrics: list) -> None:
    """With RAG_RUN_ID set, skip a case whose every metric already has a score in that run, so an
    interrupted run (judge daily limit, Ollama hang) resumes where it stopped. A case with an
    error or a missing metric is scored again; the report uses its latest rows."""
    if not os.environ.get("RAG_RUN_ID") or not REPORT_PATH.exists():
        return
    scores = {}
    for line in REPORT_PATH.open():
        row = json.loads(line)
        if row["run_id"] == RUN_ID and row["case_id"] == case["id"]:
            scores[row["metric"]] = row["score"]
    if all(scores.get(m.__name__) is not None for m in metrics):
        pytest.skip(f"already scored in run {RUN_ID}")


@pytest.mark.parametrize("case", IN_BOOK, ids=case_ids(IN_BOOK))
def test_in_book_answer_quality(case, judge):
    metrics = rag_metrics(judge)
    skip_if_scored(case, metrics)
    failures = run_case(case, metrics)
    assert not failures, "; ".join(failures)


@pytest.mark.parametrize("case", NOT_IN_BOOK, ids=case_ids(NOT_IN_BOOK))
def test_not_in_book_is_refused(case, judge):
    metrics = [refusal_metric(judge)]
    skip_if_scored(case, metrics)
    failures = run_case(case, metrics)
    assert not failures, "; ".join(failures)
