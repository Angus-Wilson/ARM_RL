#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

set +e
CONFIG_PATH=test/configs/test_tensorboard.yaml timeout --signal=TERM 3s bash scripts/tensorboard.sh > test/results/logs/tensorboard_runtime.log 2>&1
status=$?
set -e
if [[ "${status}" -ne 124 ]]; then
  cat test/results/logs/tensorboard_runtime.log >&2
  exit "${status}"
fi
grep -Eq '启动 TensorBoard：日志目录=test/results/runs，地址=http://127\.0\.0\.1:[0-9]+' test/results/logs/tensorboard_runtime.log
