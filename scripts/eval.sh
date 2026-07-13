#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

if [[ $# -ne 0 ]]; then
  echo "评估参数请写入 configs/eval.yaml；不接受命令行覆盖。" >&2
  exit 2
fi

exec uv run python -m src.evaluation.eval --config "${CONFIG_PATH:-configs/eval.yaml}"
