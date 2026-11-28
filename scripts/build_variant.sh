#!/bin/zsh
# Build a separate index for an experiment, leaving the baseline index untouched.
#
# Usage:  scripts/build_variant.sh NAME [CHUNK_SIZE] [OVERLAP]
#   e.g.  scripts/build_variant.sh fixes_1200            (current code, default 1200/200 chunks)
#         scripts/build_variant.sh small_600 600 100     (smaller chunks)
#
# Writes data/variants/NAME/{segments,chunks}.jsonl and ChromaDB collection NAME.
# Evaluate it with:
#   RAG_COLLECTION=NAME PYTHONUNBUFFERED=1 uv run pytest tests/eval/test_rag_metrics.py -s --tb=no | tee reports/NAME.log
set -euo pipefail

name=${1:?usage: scripts/build_variant.sh NAME [CHUNK_SIZE] [OVERLAP]}
size=${2:-1200}
overlap=${3:-200}
dir="data/variants/$name"

cd "${0:A:h}/.."
mkdir -p "$dir"
uv run python -m rag_philosophy.extract data/history-of-western-philosophy.pdf "$dir/segments.jsonl"
RAG_CHUNK_SIZE=$size RAG_CHUNK_OVERLAP=$overlap uv run python -m rag_philosophy.chunk "$dir/segments.jsonl" "$dir/chunks.jsonl"
RAG_COLLECTION=$name uv run python -m rag_philosophy.index "$dir/chunks.jsonl"
