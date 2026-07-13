#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"
CONFIG_PATH=test/configs/test_training_report.yaml bash scripts/training_report.sh
test -s test/results/runs/rl_smoke_test/training_report.json
test -s test/results/runs/rl_smoke_test/training_report.csv
test -s test/results/runs/rl_smoke_test/training_report.md
