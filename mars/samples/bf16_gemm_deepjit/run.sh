#!/usr/bin/env bash
# run.sh — BF16 GEMM demo 入口（自动探测解释器与仓库根）
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

PY=""
for cand in /home/test/venv-deepjit-func/bin/python python3; do
    if command -v "$cand" >/dev/null 2>&1 || [ -x "$cand" ]; then PY="$cand"; break; fi
done
[ -n "$PY" ] || { echo "no python interpreter found" >&2; exit 1; }

echo "== interpreter: $PY =="
exec "$PY" "$HERE/sample.py" "$@"