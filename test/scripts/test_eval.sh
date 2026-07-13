#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"
mkdir -p test/results/eval/rl_checkpoint
CONFIG_PATH=test/configs/test_eval.yaml bash scripts/eval.sh \
  > test/results/eval/rl_checkpoint/eval.log
grep -q "成功率:" test/results/eval/rl_checkpoint/eval.log
