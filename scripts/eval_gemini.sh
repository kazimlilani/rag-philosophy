#!/bin/zsh
# Run the DeepEval tests with Google Gemini as the judge instead of the local qwen3:8b.
# Book passages and the app's answers are sent to Google; the answering model stays local.
# On the free tier, Google may use what you send to improve its products.
#
# Usage:  scripts/eval_gemini.sh [smoke|full|models] [extra pytest args]
#   e.g.  scripts/eval_gemini.sh models                 (list the Gemini models your key can use)
#         scripts/eval_gemini.sh smoke                  (2 questions, Faithfulness only)
#         scripts/eval_gemini.sh full                   (all 11 golden cases, every metric)
#         scripts/eval_gemini.sh full -k kant           (one case)
#         RAG_JUDGE=gemini-3.5-flash-lite scripts/eval_gemini.sh smoke   (another Gemini model)
#
# Needs a key from aistudio.google.com:  export GEMINI_API_KEY=AIza...
# Output is also saved to reports/gemini_<suite>_<time>.log; scores go to reports/eval_runs.jsonl.
set -euo pipefail

suite=${1:-smoke}
(( $# )) && shift
case $suite in
  smoke)  tests=tests/eval/test_faithfulness_smoke.py ;;
  full)   tests=tests/eval/test_rag_metrics.py ;;
  models) ;;
  *)      echo "usage: scripts/eval_gemini.sh [smoke|full|models] [extra pytest args]" >&2; exit 2 ;;
esac

if [[ -z ${GEMINI_API_KEY:-} ]]; then
  echo "GEMINI_API_KEY is not set. Create a key at aistudio.google.com (Get API key), then run:" >&2
  echo "  export GEMINI_API_KEY=AIza..." >&2
  exit 1
fi

cd "${0:A:h}/.."

if [[ $suite == models ]]; then
  uv run python -c '
import os
from google import genai
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
for m in client.models.list():
    if "generateContent" in (m.supported_actions or []) and "gemini" in m.name:
        print(m.name.removeprefix("models/"))
'
  exit 0
fi

export RAG_JUDGE=${RAG_JUDGE:-gemini-3.6-flash}
mkdir -p reports
log=reports/gemini_${suite}_$(date +%Y%m%dT%H%M%S).log
echo "Judge: $RAG_JUDGE   Tests: $tests   Log: $log"
PYTHONUNBUFFERED=1 uv run pytest $tests -s --tb=line "$@" | tee $log
