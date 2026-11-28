#!/bin/zsh
# Run the DeepEval tests with a model on Groq's free API as the judge instead of the local qwen3:8b.
# Book passages and the app's answers are sent to Groq (which does not train on API data);
# the answering model stays local.
#
# Usage:  scripts/eval_groq.sh [smoke|full|models] [extra pytest args]
#   e.g.  scripts/eval_groq.sh models                   (list the models your key can use)
#         scripts/eval_groq.sh smoke                    (2 questions, Faithfulness only)
#         scripts/eval_groq.sh full -k kant             (one golden case, every metric)
#         RAG_JUDGE=qwen/qwen3.8-27b scripts/eval_groq.sh smoke   (another Groq model)
#
# Calls are not paced: the account's rate limits are managed on Groq's side, and a full run
# needs about 450,000 tokens.
#
# Needs a key from console.groq.com:  export GROQ_API_KEY=gsk_...
# Output is also saved to reports/groq_<suite>_<time>.log; scores go to reports/eval_runs.jsonl.
set -euo pipefail

suite=${1:-smoke}
(( $# )) && shift
case $suite in
  smoke)  tests=tests/eval/test_faithfulness_smoke.py ;;
  full)   tests=tests/eval/test_rag_metrics.py ;;
  models) ;;
  *)      echo "usage: scripts/eval_groq.sh [smoke|full|models] [extra pytest args]" >&2; exit 2 ;;
esac

if [[ -z ${GROQ_API_KEY:-} ]]; then
  echo "GROQ_API_KEY is not set. Create a key at console.groq.com (API Keys), then run:" >&2
  echo "  export GROQ_API_KEY=gsk_..." >&2
  exit 1
fi

cd "${0:A:h}/.."

if [[ $suite == models ]]; then
  uv run python -c '
import os
from openai import OpenAI
client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=os.environ["GROQ_API_KEY"])
for m in sorted(client.models.list(), key=lambda m: m.id):
    print(m.id)
'
  exit 0
fi

export RAG_JUDGE=${RAG_JUDGE:-openai/gpt-oss-120b}
mkdir -p reports
log=reports/groq_${suite}_$(date +%Y%m%dT%H%M%S).log
echo "Judge: $RAG_JUDGE   Tests: $tests   Log: $log"
PYTHONUNBUFFERED=1 uv run pytest $tests -s --tb=line "$@" | tee $log
