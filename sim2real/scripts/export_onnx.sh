#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

if [[ $# -ne 0 ]]; then
  echo "ONNX 参数请写入 sim2real/configs/export_onnx.yaml；不接受命令行覆盖。" >&2
  exit 2
fi

exec uv run python -m sim2real.export.export_onnx --config "${CONFIG_PATH:-sim2real/configs/export_onnx.yaml}"
