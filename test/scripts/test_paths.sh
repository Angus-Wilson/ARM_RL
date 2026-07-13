#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}/test"
bash -n ../scripts/train_rl.sh
cd "${ROOT_DIR}"
uv run python -m test.cases.check_paths
