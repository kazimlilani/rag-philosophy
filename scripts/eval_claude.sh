#!/bin/zsh
# Run the DeepEval tests with Claude as the judge instead of the local qwen3:8b.
# Book passages and the app's answers are sent to Anthropic; the answering model stays local.
#
# Usage:  scripts/eval_claude.sh [smoke|full] [extra pytest args]
#   e.g.  scripts/eval_claude.sh smoke                  (2 questions, Faithfulness only)
#         scripts/eval_claude.sh full                   (all 11 golden cases, every metric)
#         scripts/eval_claude.sh full -k kant           (one case)
#         RAG_JUDGE=claude-sonnet-5-5 scripts/eval_claude.sh full   (another Claude model)
#
# Needs an Anthropic API key:  export ANTHROPIC_API_KEY=sk-ant-...
# Output is also saved to reports/claude_<suite>_<time>.log; scores go to reports/eval_runs.jsonl.
set -euo pipefail

suite=${1:-smoke}
(( $# )) && shift
case $suite in
  smoke) tests=tests/eval/test_faithfulness_smoke.py ;;
  full)  tests=tests/eval/test_rag_metrics.py ;;
  *)     echo "usage: scripts/eval_claude.sh [smoke|full] [extra pytest args]" >&2; exit 2 ;;
esac

if [[ -z ${ANTHROPIC_API_KEY:-} ]]; then
  echo "ANTHROPIC_API_KEY is not set. Create a key at console.anthropic.com, then run:" >&2
  echo "  export ANTHROPIC_API_KEY=sk-ant-..." >&2
  exit 1
fi

cd "${0:A:h}/.."
export RAG_JUDGE=${RAG_JUDGE:-claude-haiku-5-5}
mkdir -p reports
log=reports/claude_${suite}_$(date +%Y%m%dT%H%M%S).log
echo "Judge: $RAG_JUDGE   Tests: $tests   Log: $log"
PYTHONUNBUFFERED=1 uv run pytest $tests -s --tb=line "$@" | tee $log
