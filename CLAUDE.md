# rag-philosophy

Local, privacy-first RAG app over Bertrand Russell's *A History of Western Philosophy*
(`data/history-of-western-philosophy.pdf`, 955 pages), plus a QA automation and DeepEval
evaluation suite. Everything runs on a 16 GB M1 MacBook Pro with Ollama; no cloud APIs.

The user is learning RAG and LLM QA step by step: explain each step in beginner-friendly
terms, give exact commands, and wait for their results before moving on.

## Pipeline (`src/rag_philosophy/`, run each with `uv run python -m rag_philosophy.<module>`)

| Module | Does | Output |
| --- | --- | --- |
| `extract.py` | Splits PDF pages at printed page markers (`-33-`), tags part/chapter/footnotes, skips TOC (PDF 1-8) and index (PDF 825+) | `data/processed/segments.jsonl` |
| `chunk.py` | ~1,200-char sentence chunks, 200-char overlap, never crossing chapters; `embed_text` = chapter header + text | `data/processed/chunks.jsonl` (2,047 chunks) |
| `index.py` | Embeds with `mxbai-embed-large`, stores in ChromaDB (cosine HNSW); rebuilds from scratch | `data/chroma/` |
| `search.py` | Query embedding (with mxbai query prefix) -> top-k chunks with citations | CLI |
| `answer.py` | Guardrail (best distance > 0.45 -> refuse), grounded prompt with numbered sources, `[n]` citations | CLI |
| `store.py` | Shared config. `RAG_LLM` env var overrides the answering model (default `qwen3.5:0.8b`) | |
| `judge.py` | DeepEval judge on Ollama. `RAG_JUDGE` env var (default `qwen3:8b`) | |

PDF quirks: printed pages 14-28 (PDF 32-46) and a few others lack markers; page numbers are
inferred and flagged `page_inferred` (shown as `≈p.` in citations). Front matter has
`printed_page = None`. Some characters are mis-encoded in the PDF (`Â£`, `â€`): not yet fixed.

## Tests (`tests/`, pytest `pythonpath = ["tests"]`)

- `tests/data/golden.jsonl`: 12 cases written from the book's own text (9 `in_book` with
  expected pages, 2 `not_in_book`, 1 `off_topic`). Expected answers must come from the book,
  never from general knowledge.
- `tests/test_retrieval.py`: fast, no judge (Hit@6, guardrail). 19/19 pass in ~2 s.
- `tests/eval/test_faithfulness_smoke.py`: first DeepEval test (Kant 0.83 pass, Socrates 0.50 fail).
- `tests/eval/test_rag_metrics.py`: Faithfulness, Answer Relevancy, Contextual Relevancy /
  Precision / Recall for `in_book`; custom GEval "Refusal" for `not_in_book`. Appends every
  score to `reports/eval_runs.jsonl`. ~15 min per in-book case with the local judge.

## Environment gotchas

- Judge must run on Ollama's llama.cpp runner. Homebrew Ollama 0.40.6 lacks `xgrammar` for the
  MLX runner, so `qwen3.5:*` models return HTTP 501 on structured output. Use `qwen3:*` judges.
- `LocalJudge` passes `think=False`; Qwen thinking mode triples judge time.
- `DEEPEVAL_TELEMETRY_OPT_OUT=1` is set in `tests/conftest.py`.
- DeepEval 4.3 names: `SingleTurnParams` (not `LLMTestCaseParams`).
- The network drops long downloads: use `UV_HTTP_RETRIES=5 UV_CONCURRENT_DOWNLOADS=2` and
  re-run `ollama pull` if it stalls. macOS has no `timeout` command.
- zsh in the user's terminal treats `#` lines as commands: don't put comments in commands to paste.
- PrivateGPT 1.0.1 is installed (`start-privategpt.sh`) only as a baseline; it is unusable for
  this book on 16 GB (26,829 chunks, queries never return). Don't invest further in it.

## Model decision (2026-10-25)

The answering model is `qwen3.5:0.8b` only (user decision): do not propose switching to larger
answering models. Improve faithfulness through retrieval (top_k, chunk size) and the prompt
instead. `qwen3:8b` stays installed as the DeepEval judge only.

Claude judge (added 2026-11-01): `scripts/eval_claude.sh [smoke|full] [pytest args]` runs the
eval tests with `RAG_JUDGE=claude-haiku-5-5` (`ClaudeJudge` in `judge.py`; any `claude-*` in
`CLAUDE_PRICES` works). The user runs it themselves; it needs `ANTHROPIC_API_KEY` and sends
passages and answers to Anthropic. No temperature is sent (the API rejects it), so expect small
run-to-run variation; scores from different judges are not comparable with the qwen3:8b baseline.
Each recorded score now carries `judge_cost_usd`.
The user has no Anthropic API access yet (only a Claude subscription), so the Gemini judge is
the cloud option in use: `scripts/eval_gemini.sh [smoke|full|models]`, `RAG_JUDGE=gemini-3.6-flash`
by default (`GeminiJudge`, DeepEval's `GeminiModel`; key in `GEMINI_API_KEY` from AI Studio,
free tier: rate limits, and Google may use the data). `models` lists what the key can use.
Free tier = 5 requests/min per model: `GeminiJudge.generate` spaces calls (`RAG_JUDGE_RPM`,
default 5) and waits out 429/503; a daily-quota 429 fails at once. First result (2026-11-01,
gemini-3.5-flash, served as 3.6-flash): Kant Faithfulness 1.00, missing the "theft and murder"
error that qwen3:8b caught (0.83), so Gemini Flash may be a lenient judge. It also gave
Socrates 1.00 (qwen3:8b: 0.50). Free tier is also 20 requests/day per model: spot checks only.
`RAG_STRICT_FAITHFULNESS=1` sets `penalize_ambiguous_claims` (unsupported "idk" claims fail);
recorded as `strict_faithfulness`. Not yet tried as of 2026-11-01.
Groq judge (free, no training on data): `scripts/eval_groq.sh [smoke|full|models]`,
`RAG_JUDGE=openai/gpt-oss-120b` by default (`GroqJudge`, OpenAI-compatible API via the `openai`
package; any RAG_JUDGE containing '/' goes to Groq). Key in `GROQ_API_KEY`. User decision
(2026-11-02): no pacing or rate-limit waits in `GroqJudge`; the user manages Groq's limits on
the account side and runs the full suite in one go (~450K tokens). A 429 fails that metric.
Groq calls time out after 120 s and are retried on timeouts, dropped connections and 5xx (the
first full run, `20261101T185212Z`, lost 4 metrics to 900 s timeouts). Strict-rule results so far:
Faithfulness Kant 0.50, Socrates 0.50 (both caught), Kant Contextual Relevancy 0.30,
Contextual Precision 0.92, Contextual Recall 1.00, Socrates Answer Relevancy 0.75.
OpenRouter judge (added 2026-11-03): `scripts/eval_openrouter.sh [smoke|full|models [filter]]`,
`RAG_JUDGE=qwen/qwen3.8-27b-20260814` by default (user's choice; listed as `qwen/qwen3.8-27b`,
paid, ~$0.04-0.40 in / $1.3-3 out per 1M tokens depending on provider). The script sets
`RAG_JUDGE_PROVIDER=openrouter`, which `make_judge` checks first (OpenRouter ids contain '/',
like Groq's). `OpenRouterJudge` wraps DeepEval's `OpenRouterModel` (its own retries, strict
JSON schema, cost from OpenRouter's `usage.cost` -> `judge_cost_usd`), 180 s per attempt,
max_tokens 16000, provider routing `require_parameters` + `data_collection: deny`.
Key in `OPENROUTER_API_KEY`. The script also sets `DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE=180`
(DeepEval's retry wrapper otherwise cut a thinking call at 88.5 s). First smoke run
(2026-11-03, strict rule, 416 s): Kant 0.75, Socrates 0.40, both caught; on the same Kant answer
Groq gave 0.50 in the full run.
First full OpenRouter run `20261103T181305Z` (strict, 92 min, $0.94): vs baseline Faithfulness
0.38 (1/6 scored pass), Contextual Precision 0.83, Recall 1.00, Relevancy 0.38, Answer Relevancy
0.89, Refusal 1/1. 4 metric errors: Hume and Kant Faithfulness timed out (unbounded thinking),
Thales Faithfulness got empty content (thinking used all max_tokens), Wittgenstein Refusal invalid
JSON. Spinoza Faithfulness 0.00 is a judge error ("no retrieval context is provided").
Fixes since: `reasoning: {effort: "low"}` (~20% of max_tokens for thinking) and
`OpenRouterJudge._generate` closes DeepEval's per-call async client (it printed "Event loop is
closed" ~100 times per run). Not yet re-run.
Resumable runs: a Gemini daily-limit 429 raises `DailyLimitReached` and stops the session;
with `RAG_RUN_ID` set, `test_rag_metrics.py` skips cases whose every metric is already scored
in that run.


## Status and next steps (as of 2026-10-26)

Project status doc (shared with manager): https://claude.ai/artifact/2pH3zMsMpMigtGQnAhhUSg
— "LLM & RAG QA Automation — Project Status". Keep it updated as work progresses.

Baseline run id: `20261025T132054Z`, complete (11/11 cases; Nietzsche and the 2 refusal cases
were re-run into it with `RAG_RUN_ID` after an Ollama hang). Means: Contextual Precision 0.96,
Contextual Recall 0.96, Answer Relevancy 0.89, Faithfulness 0.66 (4/9 pass), Contextual
Relevancy 0.37 (4/9), Refusal 1.00 (2/2). Retrieval finds the right passages; most retrieved
text is off-topic and the 0.8B model misattributes claims. The 8B judge is lenient: it missed
unsupported inferences in Kant, Thales and Pythagoras answers.
Golden-data issue: expected answers phrased "Russell says ..." make the judge look for the
name "Russell" in his own text (Aristotle recall 0.67). Reword before the next run.
Repeat run `20261025T193007Z` (same settings) reproduced every score exactly (temperature 0 for
the answering model and the judge), so any change > 0.05 in an experiment is a real effect.
Only flaky spot: Nietzsche Faithfulness, where the judge looped, hit the 2,048-token cap and
errored (truncated JSON) instead of scoring 0.00.

Robustness: judge calls time out after 900 s and cap output at 2,048 tokens (the judge can
loop until its 8k context fills); a metric error is recorded with `score: null` and
`error`, and the report lists errors separately. Use `caffeinate -i` for long runs.
Under memory pressure (~1.5 GB free) Ollama can deadlock while unloading a model:
`brew services restart ollama`, then finish the run with `RAG_RUN_ID=<run id> ... -k <cases>`.

Compare any later run with
`uv run python -m rag_philosophy.report 20261025T132054Z <run_id>` (`--list` shows runs).
The run `20261025T074512Z` is a 2-case trial: ignore it.

Fast suites (58 tests, ~15 s, no LLM judge): `tests/test_extract.py`, `tests/test_chunk.py`,
`tests/test_retrieval.py`. Run them after every code change.

Experiment settings (env vars; defaults reproduce the baseline): `RAG_TOP_K` (6),
`RAG_CHUNK_SIZE` (1200), `RAG_CHUNK_OVERLAP` (200), `RAG_COLLECTION` (`russell_hwp` = the
baseline index: never rebuild it), `RAG_LLM`, `RAG_JUDGE`. Build a variant index with
`scripts/build_variant.sh NAME [CHUNK_SIZE] [OVERLAP]` (writes `data/variants/NAME/`), then
evaluate with `RAG_COLLECTION=NAME PYTHONUNBUFFERED=1 uv run pytest tests/eval/test_rag_metrics.py -s --tb=no | tee reports/NAME.log`.
Each recorded score stores collection, top_k and max_distance.

Code fixes not yet in any index (the baseline used the old extraction): hyphenated compounds
("Graeco- Roman" -> "Graeco-Roman") and mojibake repair (`fix_mojibake`: 270 cases such as
"AbÃ©lard" -> "Abélard", "â€" -> "†").

Next, in order:
0. Reword golden answers to drop "Russell says" phrasing.
1. `scripts/build_variant.sh fixes_1200` and evaluate it (measures the two extraction fixes).
2. `RAG_TOP_K=3` on `fixes_1200`, and `scripts/build_variant.sh small_600 600 100`; compare each.
3. Stricter generation prompt (only cited sentences; name whose view each claim is).
4. Calibrate thresholds against hand-checked answers; grow golden set to 30+.
5. Remaining plan areas: agents with tools (`search_book`, `get_page`, `list_chapters`) and
   tool-selection evaluation; EVPP compliance mapping (requirements not yet provided);
   CI/CD; reporting and monitoring.
