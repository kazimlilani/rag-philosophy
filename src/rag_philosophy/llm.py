"""LLM answer providers for the teaching RAG app.

OpenCode's free models (OPENCODE_API_KEY / OPENCODE_BASE_URL) are the default provider.
OpenRouter's free router remains available as an optional provider. Nothing here ever
switches to a paid model or silently falls back to local Ollama: if a free provider is
missing, rate-limited, timed out or unavailable, an LLMError with a clear message is raised
and the caller shows it to the user. Local Ollama is available only when explicitly selected
(RAG_LLM_PROVIDER=ollama or the dropdown's local option).
"""
import json
import os
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from rag_philosophy.store import LLM_MODEL, _load_dotenv
from rag_philosophy.opencode import chat as opencode_chat, list_models

_load_dotenv()

DEFAULT_OPENCODE_MODEL = "beam-contributor"
DEFAULT_OPENROUTER_MODEL = "openrouter/free"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"


@dataclass
class LLMResult:
    text: str
    provider: str
    model_requested: str
    model_actual: str
    elapsed_s: float
    usage: dict = field(default_factory=dict)
    finish_reason: str | None = None


class LLMError(RuntimeError):
    """A provider failure with a user-facing message (never a silent fallback)."""

    def __init__(self, message: str, *, provider: str = "", model: str = "",
                 status: int | None = None, error_type: str = "api_error",
                 retry_after: str | None = None, elapsed_s: float | None = None):
        super().__init__(message)
        self.provider = provider
        self.model = model
        self.status = status
        self.error_type = error_type
        self.retry_after = retry_after
        self.elapsed_s = elapsed_s
        self.trace: dict | None = None


def opencode_base_url() -> str:
    return os.environ.get(
        "OPENCODE_BASE_URL", "https://opencode.ai/inference/go/openai/v1"
    ).rstrip("/")


def opencode_api_key() -> str:
    return os.environ.get("OPENCODE_API_KEY", "").strip()


def opencode_session() -> str:
    return os.environ.get("RAG_OPENCODE_SESSION", "rag-philosophy-web").strip() or "rag-philosophy-web"


def openrouter_base_url() -> str:
    return os.environ.get(
        "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
    ).rstrip("/")


def openrouter_api_key() -> str:
    return os.environ.get("OPENROUTER_API_KEY", "").strip()


def paranine_base_url() -> str:
    return os.environ.get(
        "P9_BASE_URL", "https://sovereign.paranine.com/v1"
    ).rstrip("/")


def paranine_api_key() -> str:
    return os.environ.get("P9_API_KEY", "").strip()


def default_openrouter_model() -> str:
    return (
        os.environ.get("RAG_OPENROUTER_MODEL", "").strip()
        or os.environ.get("RAG_MODEL", "").strip()
        or DEFAULT_OPENROUTER_MODEL
    )


def llm_timeout() -> float:
    try:
        return float(os.environ.get("RAG_LLM_TIMEOUT", "60"))
    except ValueError:
        return 60.0


def max_tokens() -> int:
    try:
        return int(os.environ.get("RAG_MAX_TOKENS", "1024"))
    except ValueError:
        return 1024


def default_provider() -> str:
    """'opencode' (default), 'openrouter' (optional free), or 'ollama' (optional local)."""
    return os.environ.get("RAG_LLM_PROVIDER", "opencode").strip().lower() or "opencode"


def default_target() -> tuple[str, str]:
    provider = default_provider()
    if provider in ("ollama", "local"):
        return "ollama", LLM_MODEL
    if provider == "opencode":
        model = os.environ.get("RAG_MODEL", "").strip() or DEFAULT_OPENCODE_MODEL
        return "opencode", model
    return "openrouter", default_openrouter_model()


def is_free_openrouter_model(model: str) -> bool:
    """Only the free router or explicitly free (':free' suffix) models are allowed."""
    return model == DEFAULT_OPENROUTER_MODEL or model.endswith(":free")


def is_free_opencode_model(model: str) -> bool:
    """Check if an OpenCode model id is one of the free chat models."""
    models = list_models()
    return model in {m["id"] for m in models if m.get("free", False)}


def _error_message_from_body(body: str) -> str:
    try:
        data = json.loads(body)
        err = data.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if isinstance(err, str):
            return err
        if data.get("message"):
            return str(data["message"])
    except Exception:
        pass
    return body.strip()[:300]


def chat_openrouter(model: str, messages: list[dict], *, timeout: float | None = None) -> LLMResult:
    """Send one chat completion to OpenRouter and return text + actual model + usage."""
    key = openrouter_api_key()
    if not key:
        raise LLMError(
            "OPENROUTER_API_KEY is not set. Add your free OpenRouter API key to .env "
            "(get one at https://openrouter.ai/settings/keys) and restart the server. "
            "No paid model or local fallback was used.",
            provider="OpenRouter", model=model, error_type="config",
        )
    timeout = llm_timeout() if timeout is None else timeout
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens(),
        "temperature": 0,
    }
    url = f"{openrouter_base_url()}/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "rag-philosophy-teaching/1.0",
            "X-Title": "Philosophy RAG Teaching Demo",
        },
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        message = _error_message_from_body(body)
        retry_after = e.headers.get("Retry-After") if e.headers else None
        elapsed = time.perf_counter() - start
        if e.code == 429:
            msg = (
                "OpenRouter rate limit reached (HTTP 429). The free model is busy or the "
                "free daily limit was reached; please wait and try again."
                + (f" Retry after: {retry_after}s." if retry_after else "")
                + (f" Details: {message}" if message else "")
            )
            raise LLMError(msg, provider="OpenRouter", model=model, status=429,
                           error_type="rate_limit", retry_after=retry_after,
                           elapsed_s=elapsed) from e
        if e.code in (401, 403):
            msg = f"OpenRouter rejected the API key (HTTP {e.code}). Check OPENROUTER_API_KEY in .env."
            if message:
                msg += f" Details: {message}"
            raise LLMError(msg, provider="OpenRouter", model=model, status=e.code,
                           error_type="auth", elapsed_s=elapsed) from e
        if e.code == 404:
            msg = f"OpenRouter model '{model}' is not available (HTTP 404)."
            if message:
                msg += f" Details: {message}"
            raise LLMError(msg, provider="OpenRouter", model=model, status=404,
                           error_type="model_unavailable", elapsed_s=elapsed) from e
        if e.code == 402:
            msg = (
                "OpenRouter returned HTTP 402 (payment required). The app only uses free "
                "models and will not switch to a paid one."
            )
            if message:
                msg += f" Details: {message}"
            raise LLMError(msg, provider="OpenRouter", model=model, status=402,
                           error_type="payment_required", elapsed_s=elapsed) from e
        msg = f"OpenRouter request failed (HTTP {e.code})"
        if message:
            msg += f": {message}"
        raise LLMError(msg, provider="OpenRouter", model=model, status=e.code,
                       error_type="api_error", elapsed_s=elapsed) from e
    except (TimeoutError, socket.timeout) as e:
        elapsed = time.perf_counter() - start
        raise LLMError(
            f"OpenRouter request timed out after {timeout:.0f}s. The free model may be busy; "
            "please try again. No local model was started.",
            provider="OpenRouter", model=model, status=504,
            error_type="timeout", elapsed_s=elapsed,
        ) from e
    except urllib.error.URLError as e:
        elapsed = time.perf_counter() - start
        if isinstance(e.reason, (TimeoutError, socket.timeout)):
            raise LLMError(
                f"OpenRouter request timed out after {timeout:.0f}s. The free model may be busy; "
                "please try again. No local model was started.",
                provider="OpenRouter", model=model, status=504,
                error_type="timeout", elapsed_s=elapsed,
            ) from e
        raise LLMError(
            f"Could not reach OpenRouter: {e.reason}. Check your internet connection. "
            "No local model was started.",
            provider="OpenRouter", model=model, error_type="connection",
            elapsed_s=elapsed,
        ) from e
    except Exception as e:  # malformed response, connection reset, ...
        elapsed = time.perf_counter() - start
        raise LLMError(
            f"OpenRouter request failed ({type(e).__name__}: {e}). No local model was started.",
            provider="OpenRouter", model=model, error_type="api_error",
            elapsed_s=elapsed,
        ) from e

    elapsed = time.perf_counter() - start
    try:
        data = json.loads(body)
    except json.JSONDecodeError as e:
        raise LLMError(
            "OpenRouter returned a response that was not valid JSON.",
            provider="OpenRouter", model=model, error_type="bad_response",
            elapsed_s=elapsed,
        ) from e
    if data.get("error"):
        detail = _error_message_from_body(body)
        raise LLMError(
            f"OpenRouter returned an error: {detail[:300]}",
            provider="OpenRouter", model=model, error_type="api_error",
            elapsed_s=elapsed,
        )
    try:
        choice = data["choices"][0]
        message = choice["message"]
    except (KeyError, IndexError, TypeError) as e:
        detail = _error_message_from_body(body)
        raise LLMError(
            f"OpenRouter returned an unexpected response: {detail[:200]}",
            provider="OpenRouter", model=model, error_type="bad_response",
            elapsed_s=elapsed,
        ) from e
    content = message.get("content")
    if isinstance(content, list):  # some providers return content parts
        content = "".join(
            str(part.get("text", "")) for part in content if isinstance(part, dict)
        )
    text = (content or "").strip()
    if not text:
        raise LLMError(
            "OpenRouter returned an empty answer (the free model may be overloaded). "
            "Please try again.",
            provider="OpenRouter", model=model, error_type="empty_response",
            elapsed_s=elapsed,
        )
    actual_model = data.get("model") or model
    usage = data.get("usage") or {}
    return LLMResult(
        text=text,
        provider="OpenRouter",
        model_requested=model,
        model_actual=actual_model,
        elapsed_s=elapsed,
        usage=usage if isinstance(usage, dict) else {},
        finish_reason=choice.get("finish_reason"),
    )


def chat_opencode(model: str, messages: list[dict], *, timeout: int = 120) -> LLMResult:
    """Send a chat completion to OpenCode and return text + actual model + usage."""
    key = opencode_api_key()
    if not key:
        raise LLMError(
            "OPENCODE_API_KEY is not set. Add it to .env and restart the server.",
            provider="OpenCode", model=model, error_type="config",
        )
    session = os.environ.get("RAG_OPENCODE_SESSION", "rag-philosophy-web").strip() or "rag-philosophy-web"
    try:
        text = opencode_chat(model, messages, session=session, max_tokens=max_tokens(), timeout=timeout)
    except Exception as e:
        raise LLMError(
            f"OpenCode model '{model}' failed ({type(e).__name__}: {e}). OpenCode answering is optional; "
            "select an OpenRouter free model instead.",
            provider="OpenCode", model=model, error_type="local_error", elapsed_s=0,
        ) from e
    return LLMResult(
        text=text,
        provider="OpenCode",
        model_requested=model,
        model_actual=model,
        elapsed_s=0,
        usage={},
    )


def chat_paranine(model: str, messages: list[dict], *, timeout: float | None = None) -> LLMResult:
    """Send one chat completion to Paranine's sovereign API and return text + actual model + usage."""
    key = paranine_api_key()
    if not key:
        raise LLMError(
            "P9_API_KEY is not set. Add your Paranine API key to .env "
            "(P9_API_KEY=sk_p9_...) and restart the server. "
            "No paid model or local fallback was used.",
            provider="Paranine", model=model, error_type="config",
        )
    timeout = llm_timeout() if timeout is None else timeout
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens(),
        "temperature": 0,
    }
    url = f"{paranine_base_url()}/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "rag-philosophy-teaching/1.0",
        },
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        message = _error_message_from_body(body)
        retry_after = e.headers.get("Retry-After") if e.headers else None
        elapsed = time.perf_counter() - start
        if e.code == 429:
            msg = (
                "Paranine rate limit reached (HTTP 429). "
                + (f" Retry after: {retry_after}s." if retry_after else "")
                + (f" Details: {message}" if message else "")
            )
            raise LLMError(msg, provider="Paranine", model=model, status=429,
                           error_type="rate_limit", retry_after=retry_after,
                           elapsed_s=elapsed) from e
        if e.code in (401, 403):
            msg = f"Paranine rejected the API key (HTTP {e.code}). Check P9_API_KEY in .env."
            if message:
                msg += f" Details: {message}"
            raise LLMError(msg, provider="Paranine", model=model, status=e.code,
                           error_type="auth", elapsed_s=elapsed) from e
        if e.code == 404:
            msg = f"Paranine model '{model}' is not available (HTTP 404)."
            if message:
                msg += f" Details: {message}"
            raise LLMError(msg, provider="Paranine", model=model, status=404,
                           error_type="model_unavailable", elapsed_s=elapsed) from e
        if e.code == 402:
            msg = (
                "Paranine returned HTTP 402 (payment required). "
                "Your API key may not have sufficient credits. "
                "Check your Paranine account at https://sovereign.paranine.com."
            )
            if message:
                msg += f" Details: {message}"
            raise LLMError(msg, provider="Paranine", model=model, status=402,
                           error_type="payment_required", elapsed_s=elapsed) from e
        msg = f"Paranine request failed (HTTP {e.code})"
        if message:
            msg += f": {message}"
        raise LLMError(msg, provider="Paranine", model=model, status=e.code,
                       error_type="api_error", elapsed_s=elapsed) from e
    except (TimeoutError, socket.timeout) as e:
        elapsed = time.perf_counter() - start
        raise LLMError(
            f"Paranine request timed out after {timeout:.0f}s. Please try again.",
            provider="Paranine", model=model, status=504,
            error_type="timeout", elapsed_s=elapsed,
        ) from e
    except urllib.error.URLError as e:
        elapsed = time.perf_counter() - start
        if isinstance(e.reason, (TimeoutError, socket.timeout)):
            raise LLMError(
                f"Paranine request timed out after {timeout:.0f}s. Please try again.",
                provider="Paranine", model=model, status=504,
                error_type="timeout", elapsed_s=elapsed,
            ) from e
        raise LLMError(
            f"Could not reach Paranine: {e.reason}. Check your internet connection.",
            provider="Paranine", model=model, error_type="connection",
            elapsed_s=elapsed,
        ) from e
    except Exception as e:
        elapsed = time.perf_counter() - start
        raise LLMError(
            f"Paranine request failed ({type(e).__name__}: {e}).",
            provider="Paranine", model=model, error_type="api_error",
            elapsed_s=elapsed,
        ) from e

    elapsed = time.perf_counter() - start
    try:
        data = json.loads(body)
    except json.JSONDecodeError as e:
        raise LLMError(
            "Paranine returned a response that was not valid JSON.",
            provider="Paranine", model=model, error_type="bad_response",
            elapsed_s=elapsed,
        ) from e
    if data.get("error"):
        detail = _error_message_from_body(body)
        raise LLMError(
            f"Paranine returned an error: {detail[:300]}",
            provider="Paranine", model=model, error_type="api_error",
            elapsed_s=elapsed,
        )
    try:
        choice = data["choices"][0]
        message = choice["message"]
    except (KeyError, IndexError, TypeError) as e:
        detail = _error_message_from_body(body)
        raise LLMError(
            f"Paranine returned an unexpected response: {detail[:200]}",
            provider="Paranine", model=model, error_type="bad_response",
            elapsed_s=elapsed,
        ) from e
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(
            str(part.get("text", "")) for part in content if isinstance(part, dict)
        )
    text = (content or "").strip()
    if not text:
        raise LLMError(
            "Paranine returned an empty answer. Please try again.",
            provider="Paranine", model=model, error_type="empty_response",
            elapsed_s=elapsed,
        )
    actual_model = data.get("model") or model
    usage = data.get("usage") or {}
    return LLMResult(
        text=text,
        provider="Paranine",
        model_requested=model,
        model_actual=actual_model,
        elapsed_s=elapsed,
        usage=usage if isinstance(usage, dict) else {},
        finish_reason=choice.get("finish_reason"),
    )


def chat_ollama(model: str, messages: list[dict], *, timeout: float | None = None) -> LLMResult:
    """Optional local Ollama model (off by default; may hang on low-memory machines)."""
    timeout = llm_timeout() if timeout is None else timeout
    start = time.perf_counter()
    try:
        import ollama

        client = ollama.Client(timeout=timeout)
        response = client.chat(
            model=model,
            messages=messages,
            options={"temperature": 0, "num_ctx": 8192},
            think=False,
        )
    except Exception as e:
        elapsed = time.perf_counter() - start
        raise LLMError(
            f"Local Ollama model '{model}' failed or timed out after {timeout:.0f}s "
            f"({type(e).__name__}: {e}). Local answering is optional; select an "
            "OpenRouter free model instead.",
            provider="Ollama (local)", model=model, status=504,
            error_type="local_error", elapsed_s=elapsed,
        ) from e
    elapsed = time.perf_counter() - start
    text = ((response.get("message") or {}).get("content") or "").strip()
    if not text:
        raise LLMError(
            f"Local Ollama model '{model}' returned an empty answer.",
            provider="Ollama (local)", model=model, error_type="empty_response",
            elapsed_s=elapsed,
        )
    usage = {}
    if response.get("prompt_eval_count") is not None:
        usage["prompt_tokens"] = response.get("prompt_eval_count")
    if response.get("eval_count") is not None:
        usage["completion_tokens"] = response.get("eval_count")
    return LLMResult(
        text=text,
        provider="Ollama (local)",
        model_requested=model,
        model_actual=model,
        elapsed_s=elapsed,
        usage=usage,
    )


def chat(provider: str, model: str, messages: list[dict], *,
         timeout: float | None = None) -> LLMResult:
    """Dispatch to the requested provider. Never falls back to another provider."""
    if provider in ("ollama", "local"):
        return chat_ollama(model, messages, timeout=timeout)
    if provider == "opencode":
        if not is_free_opencode_model(model):
            raise LLMError(
                f"Model '{model}' is not a free OpenCode model. Paid models are disabled; "
                "choose one of the listed OpenCode free models.",
                provider="OpenCode", model=model, status=400, error_type="paid_model_blocked",
            )
        return chat_opencode(model, messages, timeout=timeout)
    if provider == "paranine":
        return chat_paranine(model, messages, timeout=timeout)
    if provider == "openrouter":
        if not is_free_openrouter_model(model):
            raise LLMError(
                f"Model '{model}' is not a free OpenRouter model. Paid models are disabled; "
                "use 'openrouter/free' or a ':free' model.",
                provider="OpenRouter", model=model, status=400, error_type="paid_model_blocked",
            )
        return chat_openrouter(model, messages, timeout=timeout)
    raise LLMError(
        f"Unknown LLM provider '{provider}'. Use 'opencode', 'paranine', 'openrouter' or 'ollama'.",
        provider=provider, model=model, error_type="config",
    )


_models_cache: dict = {"at": 0.0, "models": [], "error": None}


def list_free_openrouter_models(max_age: float = 300.0) -> tuple[list[dict], str | None]:
    """Free OpenRouter chat models (default router first). Never returns paid models."""
    default_entry = {
        "id": DEFAULT_OPENROUTER_MODEL,
        "name": "openrouter/free — free router (default)",
        "free": True,
        "context": None,
        "description": "OpenRouter's free router automatically picks an available free model.",
    }
    now = time.time()
    if _models_cache["models"] and now - _models_cache["at"] < max_age:
        return _models_cache["models"], _models_cache["error"]
    headers = {"Accept": "application/json", "User-Agent": "rag-philosophy-teaching/1.0"}
    key = openrouter_api_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    models = [default_entry]
    error = None
    try:
        req = urllib.request.Request(
            f"{openrouter_base_url()}/models", headers=headers, method="GET"
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
        seen = {DEFAULT_OPENROUTER_MODEL}
        extra = []
        for m in data.get("data", []):
            mid = str(m.get("id", ""))
            if not mid or mid in seen:
                continue
            pricing = m.get("pricing") or {}
            try:
                prompt_price = float(pricing.get("prompt", 1) or 0)
                completion_price = float(pricing.get("completion", 1) or 0)
            except (TypeError, ValueError):
                continue
            is_free = mid.endswith(":free") or (prompt_price == 0 and completion_price == 0)
            if not is_free:
                continue
            # Keep only models that can answer a text chat request (skip image/audio/video output).
            arch = m.get("architecture") or {}
            out_mods = arch.get("output_modalities")
            in_mods = arch.get("input_modalities")
            if out_mods is not None and (set(out_mods) != {"text"} or "text" not in (in_mods or ["text"])):
                continue
            seen.add(mid)
            extra.append({
                "id": mid,
                "name": m.get("name") or mid,
                "free": True,
                "context": m.get("context_length"),
                "description": m.get("description") or "",
            })
        extra.sort(key=lambda m: m["id"])
        models.extend(extra[:40])
    except Exception as e:
        error = f"Could not fetch OpenRouter's model list ({type(e).__name__}: {e}); showing the default openrouter/free router."
    _models_cache.update(at=now, models=models, error=error)
    return models, error


def list_paranine_models(max_age: float = 300.0) -> tuple[list[dict], str | None]:
    """Chat models offered by the Paranine sovereign API."""
    _cache_key = "paranine"
    if not hasattr(list_paranine_models, "_cache"):
        list_paranine_models._cache = {"at": 0.0, "models": [], "error": None}
    cache = list_paranine_models._cache
    now = time.time()
    if cache["models"] and now - cache["at"] < max_age:
        return cache["models"], cache["error"]

    key = paranine_api_key()
    if not key:
        error = "P9_API_KEY is not set. Add it to .env and restart the server."
        cache.update(at=now, models=[], error=error)
        return [], error

    models = []
    error = None
    try:
        req = urllib.request.Request(
            f"{paranine_base_url()}/models",
            headers={"Authorization": f"Bearer {key}", "Accept": "application/json",
                     "User-Agent": "rag-philosophy-teaching/1.0"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
        for m in data.get("data", []):
            if m.get("type") != "chat":
                continue
            if m.get("status") != "live":
                continue
            modalities = m.get("modalities") or {}
            out_mods = modalities.get("output")
            in_mods = modalities.get("input")
            if out_mods is not None and (set(out_mods) != {"text"} or "text" not in (in_mods or ["text"])):
                continue
            pricing = m.get("pricing") or {}
            models.append({
                "id": m["id"],
                "name": m.get("display_name") or m["id"],
                "free": False,
                "context": m.get("context_window"),
                "description": m.get("description") or "",
                "pricing": pricing,
            })
        models.sort(key=lambda m: m["id"])
    except Exception as e:
        error = f"Could not fetch Paranine model list ({type(e).__name__}: {e})."
    cache.update(at=now, models=models, error=error)
    return models, error
