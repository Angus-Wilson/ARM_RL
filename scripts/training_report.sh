#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

if [[ $# -ne 0 ]]; then
  echo "指标导出参数请写入 configs/training_report.yaml；不接受命令行覆盖。" >&2
  exit 2
fi

exec uv run python -m src.utils.training_report --config "${CONFIG_PATH:-configs/training_report.yaml}"
