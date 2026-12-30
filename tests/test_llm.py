"""Fast tests for the hosted LLM provider layer. No real network calls or API keys needed."""
import io
import json
import urllib.error

import pytest

from rag_philosophy import llm


def _response(body: dict):
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(body).encode("utf-8")

    return FakeResponse()


def _http_error(code: int, body: dict, headers: dict | None = None):
    return urllib.error.HTTPError(
        "https://openrouter.ai/api/v1/chat/completions",
        code,
        "error",
        headers or {},
        io.BytesIO(json.dumps(body).encode("utf-8")),
    )


def test_default_provider_is_free_openrouter(monkeypatch):
    monkeypatch.delenv("RAG_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("RAG_MODEL", raising=False)
    # OpenCode is the default when OPENCODE_API_KEY is set; otherwise openrouter.
    assert llm.default_provider() == "opencode"
    assert llm.default_target() == ("opencode", "beam-contributor")


@pytest.mark.parametrize("model", ["openrouter/free", "meta-llama/llama-3.3-70b-instruct:free"])
def test_free_models_allowed(model):
    assert llm.is_free_openrouter_model(model)


@pytest.mark.parametrize("model", ["openai/gpt-4o", "anthropic/claude-sonnet-4", "openrouter/auto"])
def test_paid_or_unknown_models_rejected_without_network(model, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("network must not be called for a paid model")

    monkeypatch.setattr(llm.urllib.request, "urlopen", fail)
    with pytest.raises(llm.LLMError) as exc:
        llm.chat("openrouter", model, [{"role": "user", "content": "hi"}])
    assert exc.value.error_type == "paid_model_blocked"
    assert "free" in str(exc.value).lower()


def test_missing_api_key_is_clear_and_does_not_fallback(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "")

    def fail(*args, **kwargs):
        raise AssertionError("network must not be called without a key")

    monkeypatch.setattr(llm.urllib.request, "urlopen", fail)
    with pytest.raises(llm.LLMError) as exc:
        llm.chat_openrouter("openrouter/free", [{"role": "user", "content": "hi"}])
    assert exc.value.error_type == "config"
    assert "OPENROUTER_API_KEY" in str(exc.value)
    assert "No paid model or local fallback" in str(exc.value)


def test_openrouter_success_returns_actual_model_and_usage(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["headers"] = dict(req.headers)
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _response({
            "model": "meta-llama/llama-3.3-70b-instruct:free",
            "choices": [{"message": {"content": "Kant says [1]."}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 8, "total_tokens": 128},
        })

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    messages = [{"role": "user", "content": "hi"}]
    result = llm.chat("openrouter", "openrouter/free", messages)

    assert result.text == "Kant says [1]."
    assert result.provider == "OpenRouter"
    assert result.model_requested == "openrouter/free"
    assert result.model_actual == "meta-llama/llama-3.3-70b-instruct:free"
    assert result.usage["prompt_tokens"] == 120
    assert result.finish_reason == "stop"
    assert captured["url"].endswith("/chat/completions")
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    assert captured["payload"]["model"] == "openrouter/free"
    assert captured["payload"]["messages"] == messages
    assert captured["timeout"] == 60.0


def test_openrouter_429_reports_rate_limit(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    def fake_urlopen(req, timeout=None):
        raise _http_error(
            429,
            {"error": {"message": "free model is busy"}},
            {"Retry-After": "7"},
        )

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(llm.LLMError) as exc:
        llm.chat_openrouter("openrouter/free", [{"role": "user", "content": "hi"}])
    assert exc.value.status == 429
    assert exc.value.error_type == "rate_limit"
    assert exc.value.retry_after == "7"
    assert "Retry after: 7s" in str(exc.value)


def test_openrouter_402_never_switches_to_paid(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    def fake_urlopen(req, timeout=None):
        raise _http_error(402, {"error": {"message": "payment required"}})

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(llm.LLMError) as exc:
        llm.chat_openrouter("openrouter/free", [{"role": "user", "content": "hi"}])
    assert exc.value.status == 402
    assert exc.value.error_type == "payment_required"
    assert "will not switch to a paid one" in str(exc.value)


def test_openrouter_model_unavailable_and_auth(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    errors = []

    def fake_urlopen(req, timeout=None):
        raise errors.pop(0)

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    errors.append(_http_error(404, {"error": {"message": "No endpoints found"}}))
    with pytest.raises(llm.LLMError) as exc:
        llm.chat_openrouter("some/model:free", [{"role": "user", "content": "hi"}])
    assert exc.value.error_type == "model_unavailable"
    assert exc.value.status == 404

    errors.append(_http_error(401, {"error": {"message": "bad key"}}))
    with pytest.raises(llm.LLMError) as exc:
        llm.chat_openrouter("openrouter/free", [{"role": "user", "content": "hi"}])
    assert exc.value.error_type == "auth"
    assert exc.value.status == 401


def test_openrouter_timeout_is_clear_and_does_not_start_local(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    def fake_urlopen(req, timeout=None):
        raise TimeoutError("timed out")

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(llm.LLMError) as exc:
        llm.chat_openrouter("openrouter/free", [{"role": "user", "content": "hi"}], timeout=5)
    assert exc.value.error_type == "timeout"
    assert exc.value.status == 504
    assert "timed out after 5s" in str(exc.value)
    assert "No local model was started" in str(exc.value)


def test_openrouter_empty_answer_is_an_error(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    def fake_urlopen(req, timeout=None):
        return _response({"model": "x/free", "choices": [{"message": {"content": ""}}]})

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(llm.LLMError) as exc:
        llm.chat_openrouter("openrouter/free", [{"role": "user", "content": "hi"}])
    assert exc.value.error_type == "empty_response"


def test_free_model_list_excludes_paid_models(monkeypatch):
    monkeypatch.setattr(llm, "_models_cache", {"at": 0.0, "models": [], "error": None})

    def fake_urlopen(req, timeout=None):
        return _response({
            "data": [
                {
                    "id": "vendor/free-one:free", "name": "Free One",
                    "pricing": {"prompt": "0", "completion": "0"},
                    "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
                },
                {
                    "id": "vendor/zero-priced", "name": "Zero Priced",
                    "pricing": {"prompt": "0", "completion": "0"},
                    "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
                },
                {
                    "id": "vendor/paid-one", "name": "Paid One",
                    "pricing": {"prompt": "0.00001", "completion": "0.00002"},
                    "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
                },
                {
                    "id": "vendor/free-music", "name": "Free Music",
                    "pricing": {"prompt": "0", "completion": "0"},
                    "architecture": {"input_modalities": ["text"], "output_modalities": ["audio"]},
                },
            ]
        })

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    models, error = llm.list_free_openrouter_models(max_age=0)
    ids = [m["id"] for m in models]
    assert error is None
    assert ids[0] == "openrouter/free"
    assert "vendor/free-one:free" in ids
    assert "vendor/zero-priced" in ids
    assert "vendor/paid-one" not in ids
    assert "vendor/free-music" not in ids
    assert all(m["free"] for m in models)


def test_model_list_failure_still_offers_free_router(monkeypatch):
    monkeypatch.setattr(llm, "_models_cache", {"at": 0.0, "models": [], "error": None})

    def fake_urlopen(req, timeout=None):
        raise OSError("offline")

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    models, error = llm.list_free_openrouter_models(max_age=0)
    assert [m["id"] for m in models] == ["openrouter/free"]
    assert error and "openrouter/free" in error
