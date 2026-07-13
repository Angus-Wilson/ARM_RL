#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

if [[ $# -ne 0 ]]; then
  echo "训练参数请写入 configs/train_rl.yaml；不接受命令行覆盖。" >&2
  exit 2
fi

exec uv run python -m src.train --config "${CONFIG_PATH:-configs/train_rl.yaml}"
