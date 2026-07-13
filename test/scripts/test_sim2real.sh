#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"
CONFIG_PATH=test/configs/test_export_onnx.yaml bash sim2real/scripts/export_onnx.sh
test -s test/results/sim2real/onnx/policy.onnx
uv run python -m test.cases.check_onnx \
  test/results/sim2real/onnx/policy.onnx \
  test/results/runs/rl_smoke_test/model_0.pt
