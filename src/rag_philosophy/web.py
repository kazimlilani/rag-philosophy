"""Local web UI for the RAG app (stdlib only, no extra dependencies).

Run:  uv run python -m rag_philosophy.web
Then open http://127.0.0.1:8501 in your browser.
Set RAG_PORT to change the port.

Models in the dropdown:
  - OpenCode inference models (free ones first) via OPENCODE_API_KEY / OPENCODE_BASE_URL
    from the environment or the gitignored .env file.
  - Local Ollama model RAG_LLM (default qwen3.5:0.8b).
When the book index is not built yet (or its embedding model is missing), the selected
model answers directly without citations and the page says so.
"""
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from rag_philosophy import opencode
from rag_philosophy.store import LLM_MODEL

HOST = "127.0.0.1"
PORT = int(os.environ.get("RAG_PORT", "8501"))

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Russell RAG</title>
<style>
  :root { color-scheme: light dark; }
  body { font-family: system-ui, sans-serif; max-width: 820px; margin: 2rem auto; padding: 0 1rem; line-height: 1.5; }
  h1 { font-size: 1.4rem; }
  form { display: flex; gap: .5rem; margin: 1rem 0; flex-wrap: wrap; }
  select, input[type=text] { padding: .6rem; font-size: 1rem; }
  select { max-width: 260px; }
  input[type=text] { flex: 1; min-width: 220px; }
  button { padding: .6rem 1rem; font-size: 1rem; cursor: pointer; }
  button:disabled { cursor: wait; opacity: .6; }
  #answer { white-space: pre-wrap; padding: 1rem; border-radius: 8px; background: rgba(127,127,127,.12); min-height: 2rem; }
  #status { color: #888; font-size: .9rem; margin: .5rem 0; }
  #sources { margin-top: 1rem; font-size: .9rem; }
  #sources li { margin: .25rem 0; }
  .cited { font-weight: 600; }
  .dist { color: #888; }
  .error { color: #c33; }
</style>
</head>
<body>
<h1>Ask Russell's <em>A History of Western Philosophy</em></h1>
<p>Answers come only from the book when the index is loaded; vague or missing sources are refused.</p>
<form id="form">
  <select id="model" title="Model"></select>
  <input id="q" type="text" placeholder="e.g. What is Kant's categorical imperative?" autocomplete="off" autofocus>
  <button id="btn" type="submit">Ask</button>
</form>
<div id="status"></div>
<div id="answer"></div>
<div id="sources"></div>
<script>
const form = document.getElementById('form');
const modelEl = document.getElementById('model');
const q = document.getElementById('q');
const btn = document.getElementById('btn');
const statusEl = document.getElementById('status');
const answerEl = document.getElementById('answer');
const sourcesEl = document.getElementById('sources');
const sessionId = (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + '-' + Math.random().toString(36).slice(2));

function esc(s) {
  return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

async function loadModels() {
  try {
    const res = await fetch('/models');
    const data = await res.json();
    const oc = data.opencode || [];
    const local = data.local || [];
    let html = '';
    const free = oc.filter(m => m.free);
    const paid = oc.filter(m => !m.free);
    if (free.length) {
      html += '<optgroup label="OpenCode — free models">' +
        free.map(m => '<option value="' + esc(m.id) + '">' + esc(m.name) + ' — free</option>').join('') + '</optgroup>';
    }
    if (paid.length) {
      html += '<optgroup label="OpenCode — Go models">' +
        paid.map(m => '<option value="' + esc(m.id) + '">' + esc(m.name) + '</option>').join('') + '</optgroup>';
    }
    if (local.length) {
      html += '<optgroup label="Local Ollama">' +
        local.map(m => '<option value="' + esc(m.id) + '">' + esc(m.name) + '</option>').join('') + '</optgroup>';
    }
    modelEl.innerHTML = html || '<option value="local:default">local</option>';
    const saved = localStorage.getItem('rag-model');
    if (saved && Array.from(modelEl.options).some(o => o.value === saved)) modelEl.value = saved;
    if (data.error) statusEl.textContent = 'OpenCode model list error: ' + data.error;
  } catch (e) {
    modelEl.innerHTML = '<option value="local:default">Local model</option>';
  }
}
modelEl.addEventListener('change', () => localStorage.setItem('rag-model', modelEl.value));
loadModels();

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const question = q.value.trim();
  if (!question) return;
  btn.disabled = true;
  statusEl.textContent = 'Thinking with ' + (modelEl.selectedOptions[0] ? modelEl.selectedOptions[0].text : modelEl.value) + '...';
  answerEl.textContent = '';
  sourcesEl.innerHTML = '';
  answerEl.classList.remove('error');
  try {
    const res = await fetch('/ask', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question, model: modelEl.value, session: sessionId})
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
    answerEl.textContent = data.text;
    if (data.refused) {
      statusEl.textContent = 'Refused by the retrieval guardrail' + (data.distance != null ? ' (best distance ' + data.distance.toFixed(3) + ')' : '');
    } else if (data.mode === 'chat') {
      statusEl.textContent = data.note;
    } else {
      statusEl.textContent = 'Done in ' + data.elapsed_s.toFixed(1) + 's';
      const items = data.sources.map(s =>
        '<li class="' + (s.cited ? 'cited' : '') + '">[' + s.n + '] ' + esc(s.citation) +
        ' <span class="dist">(distance ' + s.distance.toFixed(3) + (s.cited ? ', cited' : '') + ')</span></li>'
      ).join('');
      sourcesEl.innerHTML = '<strong>Sources</strong><ul>' + items + '</ul>';
    }
  } catch (err) {
    answerEl.textContent = err.message;
    answerEl.classList.add('error');
    statusEl.textContent = '';
  } finally {
    btn.disabled = false;
  }
});
</script>
</body>
</html>
"""


def local_models() -> list[dict]:
    return [{"id": f"local:{LLM_MODEL}", "name": f"{LLM_MODEL} (local Ollama)"}]


def local_chat(model: str, system: str | None, user: str) -> str:
    import ollama

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    response = ollama.chat(
        model=model,
        messages=messages,
        options={"temperature": 0, "num_ctx": 8192},
        think=False,
    )
    return (response["message"]["content"] or "").strip()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quieter console
        print(f"{self.address_string()} - {fmt % args}")

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        elif self.path == "/models":
            error = None
            try:
                models = opencode.list_models()
            except opencode.OpenCodeError as e:
                models, error = [], str(e)
            local = local_models()
            default = next((m["id"] for m in models if m["free"]), None)
            if default is None and models:
                default = models[0]["id"]
            if default is None:
                default = local[0]["id"]
            self._json(200, {"opencode": models, "local": local, "default": default, "error": error})
        elif self.path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
        else:
            self._send(404, b"Not found", "text/plain; charset=utf-8")

    def do_POST(self):
        if self.path != "/ask":
            self._send(404, b"Not found", "text/plain; charset=utf-8")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            question = str(payload.get("question", "")).strip()
            if not question:
                self._json(400, {"error": "Please enter a question."})
                return

            requested = str(payload.get("model", "")).strip()
            session = str(payload.get("session") or "rag-philosophy-web")[:128]
            use_local = not requested or requested.startswith("local:")
            local_model = (
                requested.split(":", 1)[1] if requested.startswith("local:") and ":" in requested
                else LLM_MODEL
            )
            if local_model in ("", "default"):
                local_model = LLM_MODEL
            model_id = local_model if use_local else requested
            label = f"{model_id} (local Ollama)" if use_local else model_id

            def llm(system: str, user: str) -> str:
                if use_local:
                    return local_chat(local_model, system, user)
                return opencode.chat(
                    model_id,
                    [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    session=session,
                    max_tokens=1024,
                )

            import time

            start = time.time()
            try:
                # Imported lazily so this page still loads if the index is missing.
                from rag_philosophy.answer import answer, cite
                from rag_philosophy.store import get_collection

                if get_collection().count() == 0:
                    raise FileNotFoundError(
                        "the book index is empty (add the PDF and run extract -> chunk -> index)"
                    )
                result = answer(question, llm=llm)
            except Exception as rag_err:
                # No book index / embedding model on this machine yet: talk to the chat
                # model directly so the page still works (without citations).
                try:
                    if use_local:
                        text = local_chat(local_model, None, question)
                    else:
                        text = opencode.chat(
                            model_id,
                            [{"role": "user", "content": question}],
                            session=session,
                            max_tokens=2048,
                        )
                except opencode.OpenCodeError as e:
                    self._json(e.status if e.status and 400 <= e.status < 600 else 502, {"error": str(e)})
                    return
                self._json(200, {
                    "text": text,
                    "refused": False,
                    "distance": None,
                    "sources": [],
                    "mode": "chat",
                    "model": label,
                    "elapsed_s": time.time() - start,
                    "note": f"No book index loaded ({type(rag_err).__name__}: {rag_err}). "
                            f"Answered directly by {label} without citations.",
                })
                return

            elapsed = time.time() - start
            sources = [
                {
                    "n": n,
                    "citation": cite(h["meta"]),
                    "distance": round(float(h["distance"]), 3),
                    "cited": n in result.cited,
                }
                for n, h in enumerate(result.sources, 1)
            ]
            self._json(200, {
                "text": result.text,
                "refused": result.refused_by_retrieval,
                "distance": sources[0]["distance"] if (result.refused_by_retrieval and sources) else None,
                "sources": sources,
                "mode": "rag",
                "model": label,
                "elapsed_s": elapsed,
            })
        except opencode.OpenCodeError as e:
            self._json(e.status if e.status and 400 <= e.status < 600 else 502, {"error": str(e)})
        except Exception as e:  # surface setup errors (missing index, Ollama down) in the UI
            self._json(500, {"error": f"{type(e).__name__}: {e}"})


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Serving on http://{HOST}:{PORT}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
