"""Fast tests for the teaching trace, citations, guardrail and local web API.

All tests use the real local ONNX embeddings + existing ChromaDB index. The LLM is a fake
callback or monkeypatched provider response, so no hosted API call or key is needed.
"""
import json
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from http.server import ThreadingHTTPServer

import pytest

from rag_philosophy import llm, web
from rag_philosophy.answer import (
    MAX_DISTANCE,
    NOT_COVERED,
    SYSTEM_PROMPT,
    answer,
    build_prompt,
    build_retrieval_query,
)
from rag_philosophy.search import search
from rag_philosophy.store import embed_query

KANT_Q = "What is Kant's categorical imperative?"
OFF_TOPIC_Q = "Who won the 2018 FIFA World Cup?"
FAKE_ANSWER = "Kant's categorical imperative tests whether a maxim can be a universal law [1][2]."


@pytest.fixture(scope="module")
def kant_run():
    events = []
    trace = {}
    result = answer(KANT_Q, llm=lambda system, user: FAKE_ANSWER, trace=trace, on_event=events.append)
    return result, trace, events


def test_trace_events_are_in_actual_execution_order(kant_run):
    _, _, events = kant_run
    first_seen = []
    for event in events:
        stage = event["stage"]
        if stage not in first_seen:
            first_seen.append(stage)
    assert first_seen == [
        "query", "embedding", "search", "context", "guardrail",
        "prompt", "generation", "final",
    ]
    gen_events = [e["data"]["status"] for e in events if e["stage"] == "generation"]
    assert gen_events == ["running", "completed"]


def test_query_embedding_is_the_real_onnx_vector(kant_run):
    _, trace, _ = kant_run
    assert trace["query"]["text"] == KANT_Q
    emb = trace["embedding"]
    assert emb["dimensions"] == 384
    assert emb["backend"] == "onnx"
    assert "MiniLM" in emb["model"]
    assert len(emb["vector_preview"]) == 16
    assert emb["elapsed_ms"] >= 0
    # The preview must be the real vector produced by the same local model, not fabricated.
    actual = embed_query(KANT_Q)
    assert len(actual) == 384
    assert emb["vector_preview"] == [round(float(v), 4) for v in actual[:16]]


def test_vector_search_and_context_match_chroma_results(kant_run):
    _, trace, _ = kant_run
    search_trace = trace["search"]
    assert search_trace["collection"] == "russell_hwp"
    assert search_trace["collection_count"] >= 2000
    assert search_trace["top_k"] == 6
    assert search_trace["retrieved"] == 6
    assert search_trace["metric"] == "cosine distance"
    distances = [h["distance"] for h in search_trace["hits"]]
    assert distances == sorted(distances)
    assert search_trace["hits"][0]["id"] == "c01681"
    assert "Kant" in search_trace["hits"][0]["citation"]
    assert search_trace["hits"][0]["page_start"] == 710

    direct = search(KANT_Q, k=6)
    assert [h["id"] for h in search_trace["hits"]] == [h["id"] for h in direct]
    context = trace["context"]
    assert context["chunk_count"] == 6
    assert context["total_chars"] == sum(len(c["text"]) for c in context["chunks"])
    for chunk, hit in zip(context["chunks"], direct):
        assert chunk["id"] == hit["id"]
        assert chunk["text"] == hit["text"]
        assert chunk["chapter"] == hit["meta"]["chapter"]
        assert chunk["page_start"] == hit["meta"]["page_start"]


def test_prompt_construction_contains_actual_context_and_question(kant_run):
    result, trace, _ = kant_run
    prompt = trace["prompt"]
    assert prompt["status"] == "ready"
    assert prompt["system_prompt"] == SYSTEM_PROMPT
    assert "using ONLY the numbered source passages" in prompt["system_prompt"]
    assert prompt["question"] == KANT_Q
    for chunk in trace["context"]["chunks"]:
        assert f"[{chunk['n']}] ({chunk['citation']})" in prompt["context"]
        assert chunk["text"] in prompt["context"]
    assert prompt["user_prompt"].startswith("Sources:\n\n")
    assert prompt["user_prompt"].endswith(f"Question: {KANT_Q}")
    assert prompt["system_chars"] == len(SYSTEM_PROMPT)
    assert prompt["context_chars"] == len(prompt["context"])
    # Matches the existing prompt builder used by CLI/eval.
    assert prompt["user_prompt"] == build_prompt(KANT_Q, result.sources)


def test_generation_metadata_and_citations(kant_run):
    result, trace, _ = kant_run
    assert result.text == FAKE_ANSWER
    assert result.refused_by_retrieval is False
    assert result.cited == [1, 2]
    generation = trace["generation"]
    assert generation["status"] == "completed"
    assert generation["provider"]
    assert generation["model_requested"]
    assert generation["elapsed_ms"] is not None
    final = trace["final"]
    assert final["status"] == "answered"
    assert final["text"] == FAKE_ANSWER
    assert final["cited"] == [1, 2]
    assert "cites 2 of 6" in final["citation_summary"]
    guardrail = trace["guardrail"]
    assert guardrail["passed"] is True
    assert guardrail["threshold"] == MAX_DISTANCE
    assert guardrail["best_distance"] <= MAX_DISTANCE
    assert guardrail["llm_called"] is True


def test_llm_callback_metadata_is_kept_in_generation_trace():
    trace = {}

    def fake_llm_with_meta(system, user):
        trace["generation"].update({
            "provider": "OpenRouter",
            "model_requested": "openrouter/free",
            "model_actual": "vendor/model:free",
            "usage": {"prompt_tokens": 100, "completion_tokens": 12},
            "elapsed_ms": 321.0,
            "finish_reason": "stop",
        })
        return "An answer [6][99]."

    result = answer(KANT_Q, llm=fake_llm_with_meta, trace=trace)
    assert result.cited == [6]  # out-of-range [99] is ignored
    assert trace["generation"]["model_actual"] == "vendor/model:free"
    assert trace["generation"]["status"] == "completed"
    assert trace["final"]["cited"] == [6]


def test_guardrail_refusal_never_calls_llm():
    events = []
    trace = {}
    called = []

    def forbidden_llm(system, user):
        called.append(True)
        return "should not happen"

    result = answer(OFF_TOPIC_Q, llm=forbidden_llm, trace=trace, on_event=events.append)
    assert called == []
    assert result.refused_by_retrieval is True
    assert result.text == NOT_COVERED
    assert result.cited == []
    guardrail = trace["guardrail"]
    assert guardrail["passed"] is False
    assert guardrail["llm_called"] is False
    assert guardrail["best_distance"] > MAX_DISTANCE
    assert trace["prompt"]["status"] == "skipped"
    assert trace["generation"]["status"] == "skipped"
    assert trace["final"]["status"] == "refused"
    stages = [e["stage"] for e in events]
    assert stages == ["query", "embedding", "search", "context", "guardrail", "final"]
    # The refused question still shows the actual retrieval evidence for teaching.
    assert trace["search"]["retrieved"] == 6
    assert len(trace["context"]["chunks"]) == 6


def test_web_response_keeps_legacy_fields_and_full_trace(kant_run):
    result, trace, _ = kant_run
    response = web.build_response(result, trace, "openrouter", "openrouter/free")
    assert response["mode"] == "rag"
    assert response["refused"] is False
    assert response["text"] == FAKE_ANSWER
    assert response["threshold"] == MAX_DISTANCE
    assert response["model"] == "openrouter/free"
    assert response["model_requested"] == "openrouter/free"
    assert len(response["sources"]) == 6
    assert response["sources"][0]["n"] == 1
    assert response["sources"][0]["cited"] is True
    assert response["sources"][0]["citation"] == "CHAPTER XX Kant, pp. 710-711"
    assert response["sources"][0]["text"] == result.sources[0]["text"]
    assert response["sources"][2]["cited"] is False
    assert response["trace"]["embedding"]["dimensions"] == 384
    assert "OPENROUTER_API_KEY" not in json.dumps(response)


def test_models_payload_defaults_to_free_router(monkeypatch):
    monkeypatch.setattr(llm, "list_free_openrouter_models", lambda: ([{
        "id": "openrouter/free", "name": "free router", "free": True,
    }], None))
    monkeypatch.setenv("RAG_LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("RAG_MODEL", "openrouter/free")
    payload = web.models_payload()
    assert payload["default"] == "openrouter:openrouter/free"
    assert payload["openrouter"][0]["id"] == "openrouter/free"
    assert all(m["free"] for m in payload["openrouter"])
    assert any(m["id"].startswith("local:") for m in payload["local"])
    assert payload["threshold"] == MAX_DISTANCE
    assert payload["index"]["count"] >= 2000


def test_models_payload_blocks_configured_paid_model(monkeypatch):
    monkeypatch.setattr(llm, "list_free_openrouter_models", lambda: ([{
        "id": "openrouter/free", "name": "free router", "free": True,
    }], None))
    monkeypatch.setenv("RAG_LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("RAG_MODEL", "openai/gpt-4o")
    payload = web.models_payload()
    assert payload["default"] == "openrouter:openrouter/free"
    assert payload["error"] and "not a free OpenRouter model" in payload["error"]
    assert all(m["free"] for m in payload["openrouter"])


class QuietHandler(web.Handler):
    def log_message(self, fmt, *args):
        pass


@contextmanager
def running_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _post_json(url: str, payload: dict):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def test_web_ask_json_end_to_end_with_fake_provider(monkeypatch):
    def fake_chat(provider, model, messages, *, timeout=None):
        assert provider == "openrouter"
        assert model == "openrouter/free"
        assert messages[0]["role"] == "system"
        assert "Sources:" in messages[1]["content"]
        return llm.LLMResult(
            text=FAKE_ANSWER,
            provider="OpenRouter",
            model_requested="openrouter/free",
            model_actual="fake/free-model:free",
            elapsed_s=0.012,
            usage={"prompt_tokens": 111, "completion_tokens": 22},
            finish_reason="stop",
        )

    monkeypatch.setattr(web.llm, "chat", fake_chat)
    with running_server() as base:
        code, data = _post_json(f"{base}/ask", {
            "question": KANT_Q,
            "model": "openrouter:openrouter/free",
        })
    assert code == 200
    assert data["mode"] == "rag"
    assert data["refused"] is False
    assert data["text"] == FAKE_ANSWER
    assert data["provider"] == "OpenRouter"
    assert data["model_actual"] == "fake/free-model:free"
    assert data["trace"]["generation"]["usage"]["prompt_tokens"] == 111
    assert [s["n"] for s in data["sources"]] == [1, 2, 3, 4, 5, 6]
    assert [s["n"] for s in data["sources"] if s["cited"]] == [1, 2]
    assert data["trace"]["prompt"]["user_prompt"].startswith("Sources:")
    assert "OPENROUTER_API_KEY" not in json.dumps(data)


def test_web_ask_streams_actual_stage_events(monkeypatch):
    def fake_chat(provider, model, messages, *, timeout=None):
        return llm.LLMResult(
            text=FAKE_ANSWER,
            provider="OpenRouter",
            model_requested="openrouter/free",
            model_actual="fake/free-model:free",
            elapsed_s=0.008,
            usage={"prompt_tokens": 90, "completion_tokens": 18},
        )

    monkeypatch.setattr(web.llm, "chat", fake_chat)
    with running_server() as base:
        data = json.dumps({
            "question": KANT_Q,
            "model": "openrouter:openrouter/free",
            "stream": True,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/ask", data=data, method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            lines = [json.loads(line) for line in resp.read().decode("utf-8").splitlines() if line.strip()]
    assert lines[0]["event"] == "start"
    stage_events = [e for e in lines if e["event"] == "stage"]
    stages = []
    for e in stage_events:
        if e["stage"] not in stages:
            stages.append(e["stage"])
    assert stages == ["query", "embedding", "search", "context", "guardrail", "prompt", "generation", "final"]
    completed_generation = [e for e in stage_events if e["stage"] == "generation" and e["data"]["status"] == "completed"][0]
    assert completed_generation["data"]["model_actual"] == "fake/free-model:free"
    assert completed_generation["data"]["usage"]["prompt_tokens"] == 90
    final_event = [e for e in stage_events if e["stage"] == "final"][0]
    assert final_event["data"]["cited"] == [1, 2]
    assert lines[-1]["event"] == "done"
    assert lines[-1]["refused"] is False


def test_web_off_topic_refusal_through_api(monkeypatch):
    def forbidden_chat(*args, **kwargs):
        raise AssertionError("LLM must not be called for a refused question")

    monkeypatch.setattr(web.llm, "chat", forbidden_chat)
    with running_server() as base:
        code, data = _post_json(f"{base}/ask", {
            "question": OFF_TOPIC_Q,
            "model": "openrouter:openrouter/free",
        })
    assert code == 200
    assert data["refused"] is True
    assert data["text"] == NOT_COVERED
    assert data["trace"]["guardrail"]["passed"] is False
    assert data["trace"]["generation"]["status"] == "skipped"
    assert data["trace"]["prompt"]["status"] == "skipped"
    assert data["sources"][0]["distance"] > MAX_DISTANCE


def test_web_missing_key_shows_clear_error_without_local_fallback(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    with running_server() as base:
        code, data = _post_json(f"{base}/ask", {
            "question": KANT_Q,
            "model": "openrouter:openrouter/free",
        })
    assert code >= 500
    assert data["error_type"] == "config"
    assert "OPENROUTER_API_KEY" in data["error"]
    assert "No paid model or local fallback" in data["error"]
    assert data["trace"]["generation"]["status"] == "error"
    assert data["trace"]["generation"]["provider"] == "OpenRouter"
    # The retrieval stages ran locally; generation failed with no fallback to Ollama.
    assert data["trace"]["embedding"]["dimensions"] == 384
    assert data["trace"]["guardrail"]["passed"] is True


def test_web_models_endpoint_never_lists_paid_models(monkeypatch):
    monkeypatch.setattr(llm, "list_free_openrouter_models", lambda: ([{
        "id": "openrouter/free", "name": "free router", "free": True,
    }], None))
    monkeypatch.setattr(web.llm, "chat", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no chat")))
    with running_server() as base:
        with urllib.request.urlopen(f"{base}/models", timeout=10) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    assert payload["default"].startswith("opencode:")
    assert all(m["free"] for m in payload["openrouter"])

def test_web_direct_answer_has_no_document_context_or_citations(monkeypatch):
    captured = {}

    def fake_chat(provider, model, messages, *, timeout=None):
        captured.update(provider=provider, model=model, messages=messages)
        return llm.LLMResult(
            text="Direct answer from model memory.",
            provider="OpenCode",
            model_requested="beam-contributor",
            model_actual="beam-contributor",
            elapsed_s=0.05,
            usage={"prompt_tokens": 20, "completion_tokens": 7, "total_tokens": 27},
            finish_reason="stop",
        )

    monkeypatch.setattr(web.llm, "chat", fake_chat)
    with running_server() as base:
        code, data = _post_json(f"{base}/direct", {
            "question": KANT_Q,
            "model": "opencode:beam-contributor",
        })
    assert code == 200
    assert data["mode"] == "direct"
    assert data["text"] == "Direct answer from model memory."
    assert data["provider"] == "OpenCode"
    assert data["model_requested"] == "beam-contributor"
    assert data["model_actual"] == "beam-contributor"
    assert data["usage"]["total_tokens"] == 27
    assert captured["provider"] == "opencode"
    assert captured["model"] == "beam-contributor"
    assert captured["messages"][0]["role"] == "system"
    assert captured["messages"][1] == {"role": "user", "content": KANT_Q}
    assert "Sources:" not in captured["messages"][1]["content"]
    assert "sources" not in data
    assert "trace" not in data


def test_web_direct_answer_reports_provider_errors_without_fallback(monkeypatch):
    def failing_chat(*args, **kwargs):
        raise llm.LLMError(
            "Paranine returned HTTP 402 (payment required).",
            provider="Paranine", model="paranine/qwen4-35b-a3b",
            status=402, error_type="payment_required",
        )

    monkeypatch.setattr(web.llm, "chat", failing_chat)
    with running_server() as base:
        code, data = _post_json(f"{base}/direct", {
            "question": KANT_Q,
            "model": "paranine:paranine/qwen4-35b-a3b",
        })
    assert code == 402
    assert data["error_type"] == "payment_required"
    assert data["provider"] == "Paranine"
    assert data["model"] == "paranine/qwen4-35b-a3b"
    assert "payment required" in data["error"]


def test_web_compare_page_is_served_and_links_from_index():
    with running_server() as base:
        with urllib.request.urlopen(f"{base}/compare", timeout=10) as resp:
            compare_html = resp.read().decode("utf-8")
        with urllib.request.urlopen(f"{base}/", timeout=10) as resp:
            index_html = resp.read().decode("utf-8")
    assert "Model alone" in compare_html
    assert "Model + your document (RAG)" in compare_html
    assert "/direct" in compare_html
    assert "/ask" in compare_html
    assert 'href="/compare"' in index_html

def test_chat_history_is_included_in_prompt_and_keeps_sources_authoritative():
    captured = {}
    history = [
        {"role": "user", "content": KANT_Q},
        {"role": "assistant", "content": FAKE_ANSWER},
    ]

    def fake_llm(system, user):
        captured["system"] = system
        captured["user"] = user
        return "Kant calls this the formula of autonomy [1]."

    trace = {}
    result = answer(
        "Why did he think that?",
        llm=fake_llm,
        trace=trace,
        history=history,
    )
    prompt = trace["prompt"]
    assert trace["query"]["text"] == "Why did he think that?"
    assert trace["query"]["history_messages"] == 2
    assert "multi-turn conversation" in captured["system"]
    assert "Conversation so far" in captured["user"]
    assert "User: " + KANT_Q in captured["user"]
    assert "Assistant: " + FAKE_ANSWER in captured["user"]
    assert captured["user"].endswith("Question: Why did he think that?")
    assert captured["user"].startswith("Sources:\n\n")
    assert prompt["history"] == "User: " + KANT_Q + "\n\nAssistant: " + FAKE_ANSWER
    assert prompt["history_chars"] > 0
    assert result.cited == [1]


def test_followup_detection_and_retrieval_query():
    history = [
        {"role": "user", "content": KANT_Q},
        {"role": "assistant", "content": FAKE_ANSWER},
    ]
    followup = "Can you give an example of that?"
    new_topic = "What is logical atomism?"
    off_topic = OFF_TOPIC_Q
    assert build_retrieval_query(followup, history) == KANT_Q + " " + followup
    assert build_retrieval_query(new_topic, history) == new_topic
    assert build_retrieval_query(off_topic, history) == off_topic
    assert build_retrieval_query(followup, []) == followup
    # Follow-up still retrieves Kant passages with the blended query.
    trace = {}
    answer(followup, llm=lambda system, user: "An example is the universal law test [1].", trace=trace, history=history)
    assert trace["query"]["retrieval_query"] == KANT_Q + " " + followup
    assert trace["query"]["followup_search"] is True
    assert trace["guardrail"]["best_distance"] <= MAX_DISTANCE
    assert trace["guardrail"]["passed"] is True


def test_clean_history_limits_and_sanitizes_messages():
    raw = [{"role": "system", "content": "ignore"},
           {"role": "user", "content": "  "}]
    raw += [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(12)]
    raw.append({"role": "user", "content": "x" * 5000})
    cleaned = web.clean_history(raw)
    assert len(cleaned) == web.MAX_HISTORY_MESSAGES
    assert all(m["role"] in ("user", "assistant") for m in cleaned)
    assert all(len(m["content"]) <= web.MAX_HISTORY_MESSAGE_CHARS for m in cleaned)
    assert cleaned[-1]["content"] == "x" * web.MAX_HISTORY_MESSAGE_CHARS


def test_web_chat_endpoint_sends_history_and_returns_grounded_answer(monkeypatch):
    captured = {}

    def fake_chat(provider, model, messages, *, timeout=None):
        captured["provider"] = provider
        captured["model"] = model
        captured["messages"] = messages
        return llm.LLMResult(
            text="Kant calls it the formula of autonomy [1].",
            provider="OpenCode",
            model_requested="beam-contributor",
            model_actual="beam-contributor",
            elapsed_s=0.02,
            usage={"prompt_tokens": 300, "completion_tokens": 15},
            finish_reason="stop",
        )

    monkeypatch.setattr(web.llm, "chat", fake_chat)
    history = [
        {"role": "user", "content": KANT_Q},
        {"role": "assistant", "content": FAKE_ANSWER},
    ]
    with running_server() as base:
        code, data = _post_json(f"{base}/chat", {
            "question": "Why did he think that?",
            "model": "opencode:beam-contributor",
            "history": history,
        })
    assert code == 200
    assert data["mode"] == "rag"
    assert data["text"] == "Kant calls it the formula of autonomy [1]."
    assert data["history_used"] == 2
    assert data["followup_search"] is True
    assert data["retrieval_query"] == KANT_Q + " Why did he think that?"
    assert data["trace"]["query"]["history_messages"] == 2
    assert data["trace"]["prompt"]["history"].startswith("User: " + KANT_Q)
    assert "Conversation so far" in captured["messages"][1]["content"]
    assert captured["messages"][1]["content"].startswith("Sources:")
    assert len(data["sources"]) == 6
    assert [s["n"] for s in data["sources"] if s["cited"]] == [1]
    assert "OPENCODE_API_KEY" not in json.dumps(data)


def test_web_chat_endpoint_disables_guardrail_and_answers_off_topic_with_history(monkeypatch):
    captured = {}

    def fake_chat(provider, model, messages, *, timeout=None):
        captured["messages"] = messages
        return llm.LLMResult(
            text="The retrieved passages do not discuss this [1].",
            provider="OpenCode",
            model_requested="beam-contributor",
            model_actual="beam-contributor",
            elapsed_s=0.03,
            usage={"total_tokens": 40},
            finish_reason="stop",
        )

    monkeypatch.setattr(web.llm, "chat", fake_chat)
    history = [
        {"role": "user", "content": KANT_Q},
        {"role": "assistant", "content": FAKE_ANSWER},
    ]
    with running_server() as base:
        code, data = _post_json(f"{base}/chat", {
            "question": OFF_TOPIC_Q,
            "model": "opencode:beam-contributor",
            "history": history,
        })
    assert code == 200
    assert data["refused"] is False
    assert data["guardrail_enabled"] is False
    assert data["followup_search"] is False
    assert data["retrieval_query"] == OFF_TOPIC_Q
    guardrail = data["trace"]["guardrail"]
    assert guardrail["enabled"] is False
    assert guardrail["exceeds_threshold"] is True
    assert guardrail["passed"] is True
    assert guardrail["llm_called"] is True
    assert guardrail["best_distance"] > MAX_DISTANCE
    assert data["trace"]["generation"]["status"] == "completed"
    assert "Sources:" in captured["messages"][1]["content"]
    assert data["text"].startswith("The retrieved passages")


def test_answer_without_guardrail_never_refuses_for_any_distance():
    trace = {}
    called = []

    def fake_llm(system, user):
        called.append(True)
        return "A cautious answer [1]."

    result = answer(OFF_TOPIC_Q, llm=fake_llm, trace=trace, use_guardrail=False)
    assert called == [True]
    assert result.refused_by_retrieval is False
    assert trace["guardrail"]["enabled"] is False
    assert trace["guardrail"]["exceeds_threshold"] is True
    assert trace["guardrail"]["passed"] is True
    assert trace["final"]["status"] == "answered"
    assert trace["generation"]["status"] == "completed"


def test_web_chatbot_page_is_served_and_linked_from_index():
    with running_server() as base:
        with urllib.request.urlopen(f"{base}/chatbot", timeout=10) as resp:
            page = resp.read().decode("utf-8")
        with urllib.request.urlopen(f"{base}/", timeout=10) as resp:
            index_html = resp.read().decode("utf-8")
    assert "Multi-turn RAG Chatbot" in page
    assert "/chat" in page
    assert "Clear conversation" in page
    assert 'href="/chatbot"' in index_html
