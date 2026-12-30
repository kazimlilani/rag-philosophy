"""Local teaching web UI: watch the real RAG pipeline run over Russell's book.

Run:  uv run python -m rag_philosophy.web   (or .venv\\Scripts\\python.exe -m rag_philosophy.web)
Open: http://127.0.0.1:8501

Answer generation defaults to OpenRouter's free router (openrouter/free). It never switches
to a paid model or silently calls local Ollama. Local Ollama remains an explicit option in
the model dropdown. Embeddings are local ONNX all-MiniLM-L6-v2 and are unchanged.
"""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from rag_philosophy import llm
from rag_philosophy.answer import MAX_DISTANCE, answer, build_retrieval_query
from rag_philosophy.search import cite
from rag_philosophy.store import (
    COLLECTION,
    EMBED_BACKEND,
    EMBED_MODEL,
    LLM_MODEL,
    get_collection,
)

HOST = "127.0.0.1"
PORT = int(os.environ.get("RAG_PORT", "8501"))
PAGE_FILE = Path(__file__).resolve().parent / "static" / "index.html"
COMPARE_PAGE_FILE = Path(__file__).resolve().parent / "static" / "compare.html"
CHATBOT_PAGE_FILE = Path(__file__).resolve().parent / "static" / "chatbot.html"
ENV_FILE = Path(__file__).resolve().parent.parent.parent / ".env"
MAX_QUESTION_CHARS = 1000
MAX_HISTORY_MESSAGES = 8
MAX_HISTORY_MESSAGE_CHARS = 2000
DIRECT_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the student's question from your own knowledge, "
    "using no external documents or citations. Be concise: at most two short paragraphs."
)

# Settings that can be edited from the UI. Each entry: (env_key, label, type, default)
SETTINGS_SCHEMA = [
    ("RAG_LLM_PROVIDER", "Answer provider", "select",
     ["opencode", "paranine", "openrouter", "ollama"]),
    ("RAG_MODEL", "Answer model", "text", ""),
    ("MAX_DISTANCE", "Guardrail threshold (distance)", "number", "0.45"),
    ("RAG_TOP_K", "Top-K chunks to retrieve", "number", "6"),
    ("RAG_LLM_TIMEOUT", "LLM timeout (seconds)", "number", "60"),
    ("RAG_MAX_TOKENS", "Max output tokens", "number", "1024"),
]


def _read_env() -> dict[str, str]:
    """Read .env into a dict (simple parser, no quotes handling needed for our values)."""
    env: dict[str, str] = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            env[key.strip()] = value.strip()
    return env


def _write_env(updates: dict[str, str]) -> None:
    """Merge updates into .env, preserving comments and other keys."""
    env = _read_env()
    env.update(updates)
    lines: list[str] = []
    seen: set[str] = set()
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                lines.append(line)
                continue
            key, _, value = stripped.partition("=")
            key = key.strip()
            if key in updates:
                lines.append(f"{key}={updates[key]}")
                seen.add(key)
            else:
                lines.append(line)
    for key, value in updates.items():
        if key not in seen:
            lines.append(f"{key}={value}")
    ENV_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def encode_target(provider: str, model: str) -> str:
    if provider in ("ollama", "local"):
        return f"local:{model}"
    if provider == "opencode":
        return f"opencode:{model}"
    if provider == "paranine":
        return f"paranine:{model}"
    return f"openrouter:{model}"


def parse_model(requested: str) -> tuple[str, str]:
    """Map a dropdown value to (provider, model). Bare ids mean OpenRouter."""
    requested = (requested or "").strip()
    if not requested:
        return llm.default_target()
    if requested.startswith("local:"):
        model = requested.split(":", 1)[1].strip() or LLM_MODEL
        if model == "default":
            model = LLM_MODEL
        return "ollama", model
    if requested.startswith("openrouter:"):
        model = requested.split(":", 1)[1].strip() or llm.default_openrouter_model()
        return "openrouter", model
    if requested.startswith("opencode:"):
        model = requested.split(":", 1)[1].strip() or os.environ.get("RAG_MODEL", "").strip() or llm.DEFAULT_OPENCODE_MODEL
        return "opencode", model
    if requested.startswith("paranine:"):
        model = requested.split(":", 1)[1].strip() or "paranine/qwen4-35b-a3b"
        return "paranine", model
    return "openrouter", requested


def index_info() -> dict:
    try:
        count = get_collection().count()
    except Exception as e:
        return {"count": None, "error": f"{type(e).__name__}: {e}"}
    return {
        "count": count,
        "collection": COLLECTION,
        "embedding_model": EMBED_MODEL,
        "embedding_backend": EMBED_BACKEND,
    }


def settings_payload() -> dict:
    """Return current editable settings read from .env / environment."""
    env = _read_env()
    # Code defaults for settings that are not yet in .env
    code_defaults = {
        "MAX_DISTANCE": "0.45",
        "RAG_TOP_K": "6",
        "RAG_LLM_TIMEOUT": "60",
        "RAG_MAX_TOKENS": "1024",
    }
    settings = []
    for key, label, type_, options in SETTINGS_SCHEMA:
        current = env.get(key) or os.environ.get(key, "") or code_defaults.get(key, "")
        settings.append({
            "key": key,
            "label": label,
            "type": type_,
            "value": current,
            "options": options if type_ == "select" else None,
        })
    return {
        "settings": settings,
        "provider": env.get("RAG_LLM_PROVIDER", os.environ.get("RAG_LLM_PROVIDER", "opencode")),
        "key_configured": {
            "opencode": bool(env.get("OPENCODE_API_KEY") or os.environ.get("OPENCODE_API_KEY")),
            "openrouter": bool(env.get("OPENROUTER_API_KEY") or os.environ.get("OPENROUTER_API_KEY")),
        },
    }


def models_payload() -> dict:
    models, error = llm.list_free_openrouter_models()
    provider, model = llm.default_target()
    notes: list[str] = []
    if error:
        notes.append(error)
    if provider == "openrouter" and not llm.is_free_openrouter_model(model):
        notes.append(
            f"RAG_MODEL='{model}' is not a free OpenRouter model, so the app is defaulting "
            "to openrouter/free instead. Paid models are disabled."
        )
        model = llm.DEFAULT_OPENROUTER_MODEL
    if provider == "openrouter" and not any(m["id"] == model for m in models):
        if llm.is_free_openrouter_model(model):
            models.insert(
                1 if models and models[0]["id"] == llm.DEFAULT_OPENROUTER_MODEL else 0,
                {
                    "id": model,
                    "name": f"{model} â€” configured free model",
                    "free": True,
                    "context": None,
                    "description": "Configured by RAG_MODEL.",
                },
            )
    # Add OpenCode models if key is configured
    ocode_models = []
    ocode_error = None
    if llm.opencode_api_key():
        try:
            raw = list(llm.list_models(max_age=0))
        except Exception as e:
            raw = []
            ocode_error = f"OpenCode model list unavailable ({type(e).__name__}: {e})"
            if not error:
                error = ocode_error
        if ocode_error:
            notes.append(ocode_error)
        # list_models() already returns only chat models with free computed correctly
        ocode_free = [m for m in raw if m.get("free", False)]
        ocode_models = [{"id": m["id"], "name": m["name"] or m["id"], "free": True,
                         "context": m.get("context"), "description": m.get("description") or ""}
                        for m in ocode_free]

    # Add Paranine models if key is configured
    paranine_models = []
    paranine_error = None
    if llm.paranine_api_key():
        try:
            raw_p, paranine_error = llm.list_paranine_models(max_age=0)
        except Exception as e:
            raw_p = []
            paranine_error = f"Paranine model list unavailable ({type(e).__name__}: {e})"
        if paranine_error:
            notes.append(paranine_error)
        paranine_models = [{"id": m["id"], "name": m["name"] or m["id"], "free": False,
                            "context": m.get("context"), "description": m.get("description") or "",
                            "pricing": m.get("pricing")}
                           for m in raw_p]
    local = [
        {
            "id": f"local:{LLM_MODEL}",
            "name": f"{LLM_MODEL} â€” local Ollama (optional, may be slow/hang)",
            "free": True,
            "local": True,
        }
    ]
    return {
        "provider": provider,
        "model_requested": model,
        "default": encode_target(provider, model),
        "openrouter": models,
        "ocode": ocode_models,
        "paranine": paranine_models,
        "local": local,
        "error": " ".join(notes) or None,
        "key_configured": bool(llm.openrouter_api_key()),
        "index": index_info(),
        "threshold": MAX_DISTANCE,
        "timeout_s": llm.llm_timeout(),
    }


def clean_history(raw) -> list[dict]:
    """Keep only recent, bounded user/assistant messages from a chat request."""
    if not isinstance(raw, list):
        return []
    cleaned: list[dict] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "")).strip().lower()
        content = str(item.get("content", "")).strip()
        if role not in ("user", "assistant") or not content:
            continue
        cleaned.append({"role": role, "content": content[:MAX_HISTORY_MESSAGE_CHARS]})
    return cleaned[-MAX_HISTORY_MESSAGES:]


def run_pipeline(
    question: str,
    provider: str,
    model: str,
    trace: dict,
    on_event=None,
    history: list[dict] | None = None,
    search_query: str | None = None,
    use_guardrail: bool = True,
):
    """Execute the one real RAG pipeline and record its actual stages into `trace`."""
    if get_collection().count() == 0:
        raise RuntimeError(
            "The book index is empty. Run extract -> chunk -> index before asking a question."
        )

    def llm_call(system: str, user: str) -> str:
        result = llm.chat(
            provider,
            model,
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        if "generation" in trace:
            trace["generation"].update({
                "provider": result.provider,
                "model_requested": result.model_requested,
                "model_actual": result.model_actual,
                "usage": result.usage or {},
                "finish_reason": result.finish_reason,
                "elapsed_ms": round(result.elapsed_s * 1000, 1),
            })
        return result.text

    if provider == "paranine":
        provider_label = "Paranine"
    elif provider == "openrouter":
        provider_label = "OpenRouter"
    elif provider == "opencode":
        provider_label = "OpenCode"
    else:
        provider_label = "Ollama (local)"
    result = answer(
        question,
        llm=llm_call,
        trace=trace,
        on_event=on_event,
        llm_info={"provider": provider_label, "model_requested": model},
        history=history,
        search_query=search_query,
        use_guardrail=use_guardrail,
    )
    return result


def build_response(result, trace: dict, provider: str, model: str) -> dict:
    generation = trace.get("generation", {})
    requested = generation.get("model_requested") or model
    if requested == "callback-selected model":
        requested = model
    model_actual = generation.get("model_actual") or requested
    sources = []
    for n, hit in enumerate(result.sources, 1):
        meta = hit["meta"]
        sources.append({
            "n": n,
            "id": hit["id"],
            "citation": cite(meta),
            "chapter": meta["chapter"],
            "page_start": meta["page_start"],
            "page_end": meta["page_end"],
            "page_inferred": meta["page_inferred"],
            "distance": round(float(hit["distance"]), 4),
            "similarity": round(1.0 - float(hit["distance"]), 4),
            "cited": n in result.cited,
            "text": hit["text"],
            "kind": meta["kind"],
        })
    return {
        "text": result.text,
        "refused": result.refused_by_retrieval,
        "distance": trace.get("guardrail", {}).get("best_distance"),
        "sources": sources,
        "mode": "rag",
        "provider": generation.get("provider") or (
        "Paranine" if provider == "paranine" else
        "OpenCode" if provider == "opencode" else
        "OpenRouter" if provider == "openrouter" else "Ollama (local)"
    ),
        "model": model_actual,
        "model_requested": requested,
        "model_actual": generation.get("model_actual") or "",
        "elapsed_s": round(trace.get("timings", {}).get("total_ms", 0) / 1000, 3),
        "threshold": MAX_DISTANCE,
        "guardrail_enabled": trace.get("guardrail", {}).get("enabled", True),
        "retrieval_query": trace.get("query", {}).get("retrieval_query", ""),
        "followup_search": bool(trace.get("query", {}).get("followup_search")),
        "history_messages": trace.get("query", {}).get("history_messages", 0),
        "trace": trace,
    }


def run_direct(question: str, provider: str, model: str) -> dict:
    """Answer with the model alone: no document, no retrieval, no guardrail, no citations."""
    started = time.perf_counter()
    result = llm.chat(
        provider,
        model,
        [
            {"role": "system", "content": DIRECT_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
    )
    text = (result.text or "").strip()
    if not text:
        raise RuntimeError("The model returned an empty answer.")
    if provider == "paranine":
        label = "Paranine"
    elif provider == "openrouter":
        label = "OpenRouter"
    elif provider == "opencode":
        label = "OpenCode"
    else:
        label = "Ollama (local)"
    elapsed_s = round(time.perf_counter() - started, 3)
    return {
        "text": text,
        "mode": "direct",
        "question": question,
        "provider": result.provider or label,
        "model": result.model_actual or result.model_requested or model,
        "model_requested": result.model_requested or model,
        "model_actual": result.model_actual or "",
        "elapsed_s": elapsed_s,
        "usage": result.usage or {},
        "finish_reason": result.finish_reason,
    }


def error_payload(exc: Exception, trace: dict, provider: str = "", model: str = "") -> dict:
    status = getattr(exc, "status", None)
    if status is not None:
        try:
            status = int(status)
        except (TypeError, ValueError):
            status = None
    error_type = getattr(exc, "error_type", None) or (
        "config" if isinstance(exc, llm.LLMError) else type(exc).__name__
    )
    return {
        "error": str(exc),
        "error_type": error_type,
        "status": status,
        "provider": getattr(exc, "provider", "") or provider,
        "model": getattr(exc, "model", "") or model,
        "trace": trace,
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quieter console
        print(f"{self.address_string()} - {fmt % args}")

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload).encode(), "application/json; charset=utf-8")

    def _start_stream(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

    def _stream_event(self, payload: dict) -> None:
        self.wfile.write((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
        self.wfile.flush()

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            try:
                body = PAGE_FILE.read_bytes()
            except OSError as e:
                self._json(500, {"error": f"Teaching page not found: {e}"})
                return
            self._send(200, body, "text/html; charset=utf-8")
        elif path in ("/compare", "/compare.html"):
            try:
                body = COMPARE_PAGE_FILE.read_bytes()
            except OSError as e:
                self._json(500, {"error": f"Comparison page not found: {e}"})
                return
            self._send(200, body, "text/html; charset=utf-8")
        elif path in ("/chatbot", "/chatbot.html"):
            try:
                body = CHATBOT_PAGE_FILE.read_bytes()
            except OSError as e:
                self._json(500, {"error": f"Chatbot page not found: {e}"})
                return
            self._send(200, body, "text/html; charset=utf-8")
        elif path == "/models":
            self._json(200, models_payload())
        elif path == "/settings":
            self._json(200, settings_payload())
        elif path == "/health":
            self._json(200, {"ok": True, "index": index_info()})
        elif path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
        else:
            self._send(404, b"Not found", "text/plain; charset=utf-8")

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path == "/restart":
            self._json(200, {"ok": True, "message": "Restarting server. Please wait a few seconds, then refresh."})
            # Schedule restart in a separate thread so the response is sent first
            threading.Thread(target=_restart_server, daemon=True).start()
            return
        if path == "/settings":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(payload, dict):
                    raise ValueError("JSON body must be an object")
            except Exception as e:
                self._json(400, {"error": f"Invalid request body: {e}"})
                return
            updates: dict[str, str] = {}
            for key, _label, _type, _options in SETTINGS_SCHEMA:
                if key in payload:
                    val = str(payload[key]).strip()
                    if key == "MAX_DISTANCE":
                        try:
                            fval = float(val)
                            if not 0.0 <= fval <= 1.0:
                                raise ValueError
                        except ValueError:
                            self._json(400, {"error": f"{key} must be a number between 0 and 1."})
                            return
                    elif key in ("RAG_TOP_K", "RAG_LLM_TIMEOUT", "RAG_MAX_TOKENS"):
                        try:
                            ival = int(val)
                            if ival <= 0:
                                raise ValueError
                        except ValueError:
                            self._json(400, {"error": f"{key} must be a positive integer."})
                            return
                    elif key == "RAG_LLM_PROVIDER":
                        if val not in ("opencode", "paranine", "openrouter", "ollama"):
                            self._json(400, {"error": "Provider must be opencode, paranine, openrouter, or ollama."})
                            return
                    updates[key] = val
            if updates:
                _write_env(updates)
            self._json(200, {"ok": True, "updated": updates, "message": "Settings saved. Restart the server to apply changes."})
            return
        if path not in ("/ask", "/direct", "/chat"):
            self._send(404, b"Not found", "text/plain; charset=utf-8")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(payload, dict):
                raise ValueError("JSON body must be an object")
        except Exception as e:
            self._json(400, {"error": f"Invalid request body: {e}"})
            return

        question = str(payload.get("question", "")).strip()
        if not question:
            self._json(400, {"error": "Please enter a question."})
            return
        if len(question) > MAX_QUESTION_CHARS:
            self._json(400, {"error": f"Please keep the question under {MAX_QUESTION_CHARS} characters."})
            return

        provider, model = parse_model(str(payload.get("model", "")))

        if path == "/direct":
            try:
                response = run_direct(question, provider, model)
            except Exception as e:
                status = getattr(e, "status", None)
                code = status if isinstance(status, int) and 400 <= status < 600 else 502
                if not isinstance(e, llm.LLMError) and type(e).__name__ != "RuntimeError":
                    code = 500
                self._json(code, error_payload(e, {}, provider, model))
                return
            self._json(200, response)
            return

        if path == "/chat":
            history = clean_history(payload.get("history"))
            search_query = build_retrieval_query(question, history)
            trace = {}
            started = time.perf_counter()
            try:
                result = run_pipeline(
                    question, provider, model, trace,
                    history=history, search_query=search_query,
                    use_guardrail=False,
                )
            except Exception as e:
                status = getattr(e, "status", None)
                code = status if isinstance(status, int) and 400 <= status < 600 else 502
                if not isinstance(e, llm.LLMError) and type(e).__name__ != "RuntimeError":
                    code = 500
                err = error_payload(e, trace, provider, model)
                trace["error"] = {k: v for k, v in err.items() if k != "trace"}
                self._json(code, err)
                return
            response = build_response(result, trace, provider, model)
            response["elapsed_s"] = round(time.perf_counter() - started, 3)
            response["history_used"] = len(history)
            self._json(200, response)
            return

        stream = bool(payload.get("stream"))
        trace: dict = {}

        if stream:
            self._start_stream()
            self._stream_event({
                "event": "start",
                "provider": provider,
                "model_requested": model,
                "threshold": MAX_DISTANCE,
                "embedding_model": EMBED_MODEL,
            })
            try:
                result = run_pipeline(question, provider, model, trace, on_event=self._stream_event)
            except Exception as e:
                payload = error_payload(e, trace, provider, model)
                trace["error"] = {k: v for k, v in payload.items() if k != "trace"}
                self._stream_event({"event": "error", **trace["error"]})
                return
            response = build_response(result, trace, provider, model)
            self._stream_event({
                "event": "done",
                "elapsed_s": response["elapsed_s"],
                "model": response["model"],
                "provider": response["provider"],
                "refused": response["refused"],
            })
            return

        started = time.perf_counter()
        try:
            result = run_pipeline(question, provider, model, trace)
        except Exception as e:
            status = getattr(e, "status", None)
            code = status if isinstance(status, int) and 400 <= status < 600 else 502
            if not isinstance(e, llm.LLMError) and type(e).__name__ != "RuntimeError":
                code = 500
            payload = error_payload(e, trace, provider, model)
            trace["error"] = {k: v for k, v in payload.items() if k != "trace"}
            self._json(code, payload)
            return
        response = build_response(result, trace, provider, model)
        if "timings" in trace:
            response["elapsed_s"] = round((time.perf_counter() - started), 3)
        self._json(200, response)


def _restart_server() -> None:
    """Restart this process after a short delay (called from /restart endpoint)."""
    time.sleep(1.5)
    try:
        os.execv(sys.executable, [sys.executable, "-m", "rag_philosophy.web"])
    except Exception:
        os._exit(0)


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Serving on http://{HOST}:{PORT}  (Ctrl+C to stop)")
    print(f"Default answer provider: {llm.default_provider()} / {llm.DEFAULT_OPENROUTER_MODEL if llm.default_provider() == 'openrouter' else LLM_MODEL}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()