"""Step 3e: Answer questions from the book with citations (full RAG: retrieve + generate).

Run:  uv run python -m rag_philosophy.answer "What is Kant's categorical imperative?"

The teaching web UI uses the same function with `trace` and `on_event`: every stage below
records the real vector, search results, prompt and model response as it executes.
"""
import copy
import os
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import ollama

from rag_philosophy.search import cite, search_with_trace
from rag_philosophy.store import EMBED_BACKEND, EMBED_MODEL, LLM_MODEL

TOP_K = int(os.environ.get("RAG_TOP_K", "6"))  # chunks given to the LLM
MAX_DISTANCE = float(os.environ.get("MAX_DISTANCE", "0.45"))  # if even the best chunk is farther than this, the book doesn't cover it
NOT_COVERED = "The book does not appear to cover this question."

SYSTEM_PROMPT = f"""You answer questions about Bertrand Russell's "A History of Western Philosophy"
using ONLY the numbered source passages provided.

Rules:
- Use only information stated in the sources. Do not add facts from your own knowledge.
- After every claim, cite the source number(s) in square brackets, e.g. [1] or [2][4].
- If the sources do not contain the answer, reply exactly: "{NOT_COVERED}"
- Distinguish Russell's own opinions from the views of the philosophers he describes.
- Be concise: at most two short paragraphs. Quote short phrases only, never long passages."""

CHAT_SYSTEM_ADDENDUM = """
- This is a multi-turn conversation. The user message includes "Conversation so far" so you can
  resolve follow-up references such as "it", "he" or "that". Use the conversation only to
  understand what the question refers to; factual claims must still come from the sources above."""


@dataclass
class Answer:
    question: str
    text: str
    sources: list[dict] = field(default_factory=list)  # chunks shown to the LLM, in [n] order
    cited: list[int] = field(default_factory=list)  # source numbers the answer actually cites
    refused_by_retrieval: bool = False  # True when the distance guardrail blocked the LLM


def context_block(hits: list[dict]) -> str:
    """The actual numbered source passages added to the prompt (stage 5)."""
    blocks = [f"[{n}] ({cite(h['meta'])})\n{h['text']}" for n, h in enumerate(hits, 1)]
    return "\n\n".join(blocks)


def history_block(history: list[dict] | None) -> str:
    """Format previous chat messages for the grounded prompt."""
    if not history:
        return ""
    lines = []
    for msg in history:
        role = str(msg.get("role", "")).strip().lower()
        content = str(msg.get("content", "")).strip()
        if role not in ("user", "assistant") or not content:
            continue
        label = "User" if role == "user" else "Assistant"
        lines.append(f"{label}: {content}")
    return "\n\n".join(lines)


def build_prompt(question: str, hits: list[dict], history: list[dict] | None = None) -> str:
    base = "Sources:\n\n" + context_block(hits)
    history_text = history_block(history)
    if history_text:
        base += (
            "\n\nConversation so far (use only to resolve references; facts still need citations):\n"
            + history_text
        )
    return base + f"\n\nQuestion: {question}"


_FOLLOWUP_RE = re.compile(
    r"\b(it|its|it's|this|that|these|those|they|them|their|theirs|he|him|his|"
    r"she|her|hers|one|ones|former|latter|above|same|such)\b",
    re.IGNORECASE,
)
_SHORT_FOLLOWUP_RE = re.compile(
    r"\b(more|else|why|how|example|examples|explain|elaborate|continue|and|but|so|then)\b",
    re.IGNORECASE,
)


def is_followup_question(question: str, history: list[dict] | None) -> bool:
    """True when a new question likely refers back to the previous exchange."""
    if not history:
        return False
    has_prev_user = any(
        str(m.get("role", "")).lower() == "user" and str(m.get("content", "")).strip()
        for m in history
    )
    if not has_prev_user:
        return False
    q = (question or "").strip()
    if _FOLLOWUP_RE.search(q):
        return True
    return len(q.split()) <= 6 and bool(_SHORT_FOLLOWUP_RE.search(q))


def build_retrieval_query(question: str, history: list[dict] | None) -> str:
    """For follow-up questions, blend the previous user question into the search query."""
    if not is_followup_question(question, history):
        return question
    prev_user = ""
    for msg in reversed(history or []):
        if str(msg.get("role", "")).lower() == "user" and str(msg.get("content", "")).strip():
            prev_user = str(msg["content"]).strip()
            break
    if not prev_user:
        return question
    return f"{prev_user} {question}"


def _emit(on_event: Callable[[dict], None] | None, stage: str, data: dict) -> None:
    if on_event is not None:
        # Snapshot the data: the live dicts are updated as the pipeline advances.
        on_event({"event": "stage", "stage": stage, "data": copy.deepcopy(data)})


def _public_hit(n: int, hit: dict) -> dict:
    meta = hit["meta"]
    distance = float(hit["distance"])
    return {
        "n": n,
        "id": hit["id"],
        "chapter": meta["chapter"],
        "part": meta["part"],
        "page_start": meta["page_start"],
        "page_end": meta["page_end"],
        "page_inferred": meta["page_inferred"],
        "kind": meta["kind"],
        "citation": cite(meta),
        "distance": round(distance, 4),
        "similarity": round(1.0 - distance, 4),
        "preview": hit["text"][:320],
        "chars": len(hit["text"]),
    }


def answer(
    question: str,
    k: int = TOP_K,
    llm: Callable[[str, str], str] | None = None,
    trace: dict | None = None,
    on_event: Callable[[dict], None] | None = None,
    llm_info: dict | None = None,
    history: list[dict] | None = None,
    search_query: str | None = None,
    use_guardrail: bool = True,
) -> Answer:
    """Retrieve chunks and generate a grounded answer.

    llm(system_prompt, user_prompt) -> text can replace the default local Ollama model
    (the web UI uses this for the selected hosted free model). `trace` is filled in place
    with the real data of each stage; `on_event` receives stage updates as they happen.
    If the guardrail refuses, the LLM is never called.
    """
    started = time.perf_counter()
    trace = trace if trace is not None else {}
    trace.clear()

    history = history or []
    retrieval_query = (search_query or "").strip() or build_retrieval_query(question, history or None)
    trace["query"] = {
        "text": question,
        "retrieval_query": retrieval_query,
        "history_messages": len(history),
        "followup_search": retrieval_query != question,
        "chars": len(question),
        "words": len(question.split()),
        "top_k": k,
    }
    _emit(on_event, "query", trace["query"])

    def record_embedding(vector: list[float], embed_ms: float) -> None:
        preview = [round(float(v), 4) for v in vector[:16]]
        trace["embedding"] = {
            "model": EMBED_MODEL,
            "backend": EMBED_BACKEND,
            "dimensions": len(vector),
            "elapsed_ms": embed_ms,
            "vector_preview": preview,
            "preview_note": f"first {len(preview)} of {len(vector)} numbers (rounded)",
            "norm": round(sum(float(v) * float(v) for v in vector) ** 0.5, 4),
        }
        _emit(on_event, "embedding", trace["embedding"])

    search_trace = search_with_trace(retrieval_query, k=k, on_embedding=record_embedding)
    hits = search_trace["hits"]

    trace["search"] = {
        "collection": search_trace["collection"],
        "collection_count": search_trace["collection_count"],
        "top_k": k,
        "retrieved": len(hits),
        "metric": "cosine distance",
        "elapsed_ms": search_trace["search_ms"],
        "hits": [_public_hit(n, h) for n, h in enumerate(hits, 1)],
    }
    _emit(on_event, "search", trace["search"])

    trace["context"] = {
        "chunk_count": len(hits),
        "total_chars": sum(len(h["text"]) for h in hits),
        "chunks": [
            {
                "n": n,
                "id": h["id"],
                "citation": cite(h["meta"]),
                "chapter": h["meta"]["chapter"],
                "page_start": h["meta"]["page_start"],
                "page_end": h["meta"]["page_end"],
                "page_inferred": h["meta"]["page_inferred"],
                "kind": h["meta"]["kind"],
                "text": h["text"],
                "chars": len(h["text"]),
            }
            for n, h in enumerate(hits, 1)
        ],
    }
    _emit(on_event, "context", trace["context"])

    best_distance = float(hits[0]["distance"]) if hits else None
    exceeds_threshold = (not hits) or (
        best_distance is not None and best_distance > MAX_DISTANCE
    )
    refused = exceeds_threshold and use_guardrail
    if refused:
        decision = "refuse"
    elif not use_guardrail:
        decision = "continue to prompt and LLM (guardrail disabled)"
    else:
        decision = "continue to prompt and LLM"
    guardrail = {
        "enabled": use_guardrail,
        "threshold": MAX_DISTANCE,
        "best_distance": round(best_distance, 4) if best_distance is not None else None,
        "best_similarity": round(1.0 - best_distance, 4) if best_distance is not None else None,
        "best_chunk": hits[0]["id"] if hits else None,
        "exceeds_threshold": exceeds_threshold,
        "passed": not refused,
        "decision": decision,
        "llm_called": not refused,
    }
    trace["guardrail"] = guardrail
    _emit(on_event, "guardrail", guardrail)

    if refused:
        trace["prompt"] = {"status": "skipped", "reason": "guardrail refused the question"}
        trace["generation"] = {"status": "skipped", "reason": "guardrail refused the question"}
        trace["final"] = {
            "text": NOT_COVERED,
            "cited": [],
            "status": "refused",
            "citation_summary": "No answer generated, so no citations.",
        }
        trace["timings"] = {
            "embedding_ms": search_trace["embed_ms"],
            "search_ms": search_trace["search_ms"],
            "total_ms": round((time.perf_counter() - started) * 1000, 1),
        }
        _emit(on_event, "final", trace["final"])
        return Answer(question, NOT_COVERED, hits, refused_by_retrieval=True)

    context = context_block(hits)
    history_text = history_block(history)
    system_prompt = SYSTEM_PROMPT + (CHAT_SYSTEM_ADDENDUM if history_text else "")
    user_prompt = build_prompt(question, hits, history or None)
    trace["prompt"] = {
        "status": "ready",
        "system_prompt": system_prompt,
        "context": context,
        "history": history_text,
        "question": question,
        "user_prompt": user_prompt,
        "system_chars": len(system_prompt),
        "context_chars": len(context),
        "history_chars": len(history_text),
        "question_chars": len(question),
    }
    _emit(on_event, "prompt", trace["prompt"])

    if llm is None:
        initial_provider, initial_model = "Ollama (local)", LLM_MODEL
    else:
        initial_provider = (llm_info or {}).get("provider") or "Custom LLM callback"
        initial_model = (llm_info or {}).get("model_requested") or "callback-selected model"
    generation = {
        "status": "running",
        "provider": initial_provider,
        "model_requested": initial_model,
        "model_actual": "",
        "usage": {},
        "finish_reason": None,
    }
    trace["generation"] = generation
    _emit(on_event, "generation", generation)

    gen_started = time.perf_counter()
    try:
        if llm is None:
            response = ollama.chat(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                options={"temperature": 0, "num_ctx": 8192},
                think=False,
            )
            text = (response["message"]["content"] or "").strip()
            usage = {}
            if response.get("prompt_eval_count") is not None:
                usage["prompt_tokens"] = response.get("prompt_eval_count")
            if response.get("eval_count") is not None:
                usage["completion_tokens"] = response.get("eval_count")
            generation.update({
                "provider": "Ollama (local)",
                "model_requested": LLM_MODEL,
                "model_actual": LLM_MODEL,
                "usage": usage,
                "finish_reason": response.get("done_reason"),
            })
        else:
            returned = llm(system_prompt, user_prompt)
            text = (returned.text if hasattr(returned, "text") else returned).strip()
        wall_ms = round((time.perf_counter() - gen_started) * 1000, 1)
        if not text:
            raise RuntimeError("The model returned an empty answer.")
        generation["status"] = "completed"
        generation["answer_chars"] = len(text)
        generation["wall_ms"] = wall_ms
        generation.setdefault("elapsed_ms", wall_ms)
        trace["generation"] = generation
        _emit(on_event, "generation", generation)
    except Exception as e:
        wall_ms = round((time.perf_counter() - gen_started) * 1000, 1)
        generation.update({
            "status": "error",
            "error": str(e),
            "error_type": getattr(e, "error_type", type(e).__name__),
            "http_status": getattr(e, "status", None),
            "wall_ms": wall_ms,
        })
        if getattr(e, "provider", ""):
            generation["provider"] = e.provider
        if getattr(e, "model", ""):
            generation["model_requested"] = e.model
        if getattr(e, "elapsed_s", None) is not None:
            generation["elapsed_ms"] = round(e.elapsed_s * 1000, 1)
        trace["generation"] = generation
        trace["timings"] = {
            "embedding_ms": search_trace["embed_ms"],
            "search_ms": search_trace["search_ms"],
            "total_ms": round((time.perf_counter() - started) * 1000, 1),
        }
        _emit(on_event, "generation", generation)
        raise

    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(hits)})
    trace["final"] = {
        "text": text,
        "cited": cited,
        "status": "answered",
        "citation_summary": (
            f"The answer cites {len(cited)} of {len(hits)} retrieved sources."
            if cited
            else "The model did not include a [n] citation marker."
        ),
        "model_refused": text.strip() == NOT_COVERED,
    }
    trace["timings"] = {
        "embedding_ms": search_trace["embed_ms"],
        "search_ms": search_trace["search_ms"],
        "generation_ms": generation.get("elapsed_ms", generation["wall_ms"]),
        "total_ms": round((time.perf_counter() - started) * 1000, 1),
    }
    _emit(on_event, "final", trace["final"])
    return Answer(question, text, hits, cited)


def main() -> None:
    question = " ".join(sys.argv[1:]) or "What is Kant's categorical imperative?"
    start = time.time()
    result = answer(question)

    print(f"Q: {question}\n")
    print(result.text, "\n")
    if result.refused_by_retrieval:
        print(f"(guardrail: best match distance {result.sources[0]['distance']:.3f} > {MAX_DISTANCE})")
    else:
        print("Sources:")
        for n, h in enumerate(result.sources, 1):
            mark = "*" if n in result.cited else " "
            print(f" {mark}[{n}] {cite(h['meta'])}   (distance {h['distance']:.3f})")
        print("  * = cited in the answer")
    print(f"\n{time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
