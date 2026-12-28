"""Small client for the OpenCode inference API (OpenAI-compatible chat + models).

Credentials come from the environment or the gitignored .env file (loaded by store.py):

    OPENCODE_API_KEY=...
    OPENCODE_BASE_URL=https://opencode.ai/inference/go/openai/v1
"""
import json
import os
import time
import urllib.error
import urllib.request

from rag_philosophy.store import _load_dotenv  # imported for its .env side effect

_load_dotenv()

OPENCODE_API_KEY = os.environ.get("OPENCODE_API_KEY", "")
OPENCODE_BASE_URL = os.environ.get(
    "OPENCODE_BASE_URL", "https://opencode.ai/inference/go/openai/v1"
).rstrip("/")
USER_AGENT = "rag-philosophy-local/1.0"


class OpenCodeError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _request(path: str, payload: dict | None = None, method: str = "GET",
             extra_headers: dict | None = None, timeout: int = 120) -> dict:
    url = f"{OPENCODE_BASE_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "Authorization": f"Bearer {OPENCODE_API_KEY}",
        "User-Agent": USER_AGENT,
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    headers.update(extra_headers or {})
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        message = body[:300]
        try:
            err = json.loads(body).get("error")
            if isinstance(err, dict) and err.get("message"):
                message = err["message"]
            elif isinstance(err, str):
                message = err
        except Exception:
            pass
        raise OpenCodeError(message or f"HTTP {e.code}", e.code) from e
    except urllib.error.URLError as e:
        raise OpenCodeError(f"Cannot reach OpenCode API: {e.reason}") from e


_params_cache: dict[tuple[str, str], dict] = {}


def _model_params(model_id: str) -> dict:
    """Look up sampling limits for a model (some models reject temperature/max_tokens)."""
    key = (model_id, OPENCODE_BASE_URL)
    if key not in _params_cache:
        try:
            info = _request("/models", timeout=30)
            _params_cache[key] = {m["id"]: m for m in info.get("data", [])}
        except OpenCodeError:
            _params_cache[key] = {}
    return _params_cache[key].get(model_id, {})


def _price(section: dict | None) -> float:
    try:
        return float((section or {}).get("price"))
    except (TypeError, ValueError):
        return 1.0


_models_cache: dict = {"at": 0.0, "models": []}


def list_models(max_age: float = 300.0) -> list[dict]:
    """Chat models offered by the API, free ones first."""
    if not OPENCODE_API_KEY:
        return []
    if _models_cache["models"] and time.time() - _models_cache["at"] < max_age:
        return _models_cache["models"]
    data = _request("/models", timeout=30)
    _params_cache[(OPENCODE_API_KEY, OPENCODE_BASE_URL)] = {}
    cache_by_id = {}
    models = []
    for m in data.get("data", []):
        cache_by_id[m["id"]] = m
        if m.get("type") != "chat":
            continue
        cost = (m.get("cost") or {}).get("text") or {}
        free = _price(cost.get("input")) == 0 and _price(cost.get("output")) == 0
        go = m.get("go") or {}
        models.append({
            "id": m["id"],
            "name": m.get("name", m["id"]),
            "free": free,
            "training": bool(go.get("training")),
            "description": m.get("description", ""),
            "context": (m.get("limit") or {}).get("context"),
        })
    _params_cache[(OPENCODE_API_KEY, OPENCODE_BASE_URL)] = cache_by_id
    models.sort(key=lambda m: (not m["free"], m["id"]))
    _models_cache["models"] = models
    _models_cache["at"] = time.time()
    return models


def chat(model: str, messages: list[dict], session: str | None = None,
         max_tokens: int | None = None, timeout: int = 120) -> str:
    """Send a chat completion request and return the assistant's text."""
    if not OPENCODE_API_KEY:
        raise OpenCodeError("OPENCODE_API_KEY is not set (put it in .env)")
    payload: dict = {"model": model, "messages": messages}
    if max_tokens:
        payload["max_tokens"] = max_tokens
    # Only send temperature if the model says it accepts it (Claude etc. reject it).
    caps = (_model_params(model).get("capabilities") or {})
    if caps.get("temperature") is True:
        payload["temperature"] = 0
    headers = {"x-opencode-session": session or "rag-philosophy-web"}
    data = _request("/chat/completions", payload, method="POST",
                    extra_headers=headers, timeout=timeout)
    try:
        msg = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as e:
        raise OpenCodeError(f"Unexpected response from OpenCode API: {str(data)[:200]}") from e
    text = (msg.get("content") or "").strip()
    if not text:
        text = (msg.get("reasoning_content") or "").strip()
    return text
