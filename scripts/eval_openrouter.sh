#!/bin/zsh
# Run the DeepEval tests with a model on OpenRouter as the judge instead of the local qwen3:8b.
# Book passages and the app's answers are sent to OpenRouter and the provider serving the model
# (only providers that do not store or train on prompts); the answering model stays local.
#
# Usage:  scripts/eval_openrouter.sh [smoke|full|models] [extra pytest args]
#   e.g.  scripts/eval_openrouter.sh models qwen          (models with structured output; filter optional)
#         scripts/eval_openrouter.sh smoke                (2 questions, Faithfulness only)
#         scripts/eval_openrouter.sh full                 (all 11 golden cases, every metric)
#         scripts/eval_openrouter.sh full -k kant         (one case)
#         RAG_JUDGE=openai/gpt-oss-120b scripts/eval_openrouter.sh smoke   (another OpenRouter model)
#
# Needs a key from openrouter.ai (Keys):  export OPENROUTER_API_KEY=sk-or-...
# Paid models bill the account's credits; the cost of each score is in reports/eval_runs.jsonl.
# Output is also saved to reports/openrouter_<suite>_<time>.log.
set -euo pipefail

suite=${1:-smoke}
(( $# )) && shift
case $suite in
  smoke)  tests=tests/eval/test_faithfulness_smoke.py ;;
  full)   tests=tests/eval/test_rag_metrics.py ;;
  models) ;;
  *)      echo "usage: scripts/eval_openrouter.sh [smoke|full|models] [extra pytest args]" >&2; exit 2 ;;
esac

cd "${0:A:h}/.."

if [[ $suite == models ]]; then
  uv run python - "${1:-}" <<'EOF'
import json, sys, urllib.request
term = sys.argv[1].lower()
with urllib.request.urlopen("https://openrouter.ai/api/v1/models", timeout=60) as r:
    models = json.load(r)["data"]
for m in sorted(models, key=lambda m: m["id"]):
    if "structured_outputs" in m.get("supported_parameters", []) and term in m["id"].lower():
        p = m["pricing"]
        print(f"{m['id']:<55} ${float(p['prompt']) * 1e6:.2f} in / ${float(p['completion']) * 1e6:.2f} out per 1M tokens")
EOF
  exit 0
fi

if [[ -z ${OPENROUTER_API_KEY:-} ]]; then
  echo "OPENROUTER_API_KEY is not set. Create a key at openrouter.ai (Keys), then run:" >&2
  echo "  export OPENROUTER_API_KEY=sk-or-..." >&2
  exit 1
fi

export RAG_JUDGE_PROVIDER=openrouter
# DeepEval's retry wrapper cut a thinking call off at 88 s; match the client's 180 s instead.
export DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE=${DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE:-180}
export RAG_JUDGE=${RAG_JUDGE:-qwen/qwen3.8-27b-20260814}
mkdir -p reports
log=reports/openrouter_${suite}_$(date +%Y%m%dT%H%M%S).log
echo "Judge: $RAG_JUDGE (OpenRouter)   Tests: $tests   Log: $log"
PYTHONUNBUFFERED=1 uv run pytest $tests -s --tb=line "$@" | tee $log
