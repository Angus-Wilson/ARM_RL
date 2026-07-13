#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"
CONFIG_PATH=test/configs/test_train_rl.yaml bash scripts/train_rl.sh
uv run python test/cases/check_checkpoint.py test/results/runs/rl_smoke_test/model_0.pt
