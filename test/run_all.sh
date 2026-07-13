#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
mkdir -p test/results/{logs,reports,runs,eval,sim2real}

run_step() {
  local name="$1"
  shift
  echo "==> ${name}"
  "$@" > "test/results/logs/${name}.log" 2>&1
}

uv run python test/cases/snapshot_official_assets.py test/results/reports/official_assets_before.json
run_step imports bash test/scripts/test_imports.sh
run_step paths bash test/scripts/test_paths.sh
run_step train_rl bash test/scripts/test_train_rl.sh
run_step eval bash test/scripts/test_eval.sh
run_step training_report bash test/scripts/test_training_report.sh
run_step tensorboard bash test/scripts/test_tensorboard.sh
run_step sim2real bash test/scripts/test_sim2real.sh
uv run python test/cases/snapshot_official_assets.py test/results/reports/official_assets_after.json
uv run python test/cases/write_report.py
echo "All implemented ARM_RL end-to-end tests passed."
