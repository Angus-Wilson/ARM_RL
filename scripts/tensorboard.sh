#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

if [[ $# -ne 0 ]]; then
  echo "TensorBoard 参数请写入 configs/tensorboard.yaml；不接受命令行覆盖。" >&2
  exit 2
fi

CONFIG_FILE="${CONFIG_PATH:-configs/tensorboard.yaml}"
read_yaml() {
  uv run python -c '
import sys
from pathlib import Path
import yaml
config_path, section, key = sys.argv[1:]
with Path(config_path).open(encoding="utf-8") as file:
    config = yaml.safe_load(file) or {}
expected = {"paths": {"log_dir"}, "logging": {"host", "port_start", "port_end"}}
if not isinstance(config, dict):
    raise SystemExit("配置必须是 YAML mapping")
if set(config) != set(expected):
    raise SystemExit("未知或缺少配置 section: 仅允许 paths、logging")
for section_name, keys in expected.items():
    section_value = config.get(section_name)
    if not isinstance(section_value, dict) or set(section_value) != keys:
        raise SystemExit(f"未知或缺少配置字段: {section_name}")
value = config[section][key]
print(value)
' "${CONFIG_FILE}" "$1" "$2"
}

LOGDIR="$(read_yaml paths log_dir)"
HOST="$(read_yaml logging host)"
PORT_START="$(read_yaml logging port_start)"
PORT_END="$(read_yaml logging port_end)"

if [[ ! -d "${LOGDIR}" ]]; then
  echo "TensorBoard 日志目录不存在: ${LOGDIR}" >&2
  exit 1
fi
if ! [[ "${PORT_START}" =~ ^[0-9]+$ && "${PORT_END}" =~ ^[0-9]+$ ]]   || (( PORT_START < 1 || PORT_END > 65535 || PORT_START > PORT_END )); then
  echo "端口范围无效: ${PORT_START}-${PORT_END}" >&2
  exit 1
fi

PORT=""
for candidate in $(seq "${PORT_START}" "${PORT_END}"); do
  if ! ss -H -ltn "sport = :${candidate}" | grep -q .; then
    PORT="${candidate}"
    break
  fi
done

if [[ -z "${PORT}" ]]; then
  echo "端口范围 ${PORT_START}-${PORT_END} 中没有可用端口。" >&2
  exit 1
fi

echo "启动 TensorBoard：日志目录=${LOGDIR}，地址=http://${HOST}:${PORT}"
exec uv run python -m tensorboard.main --logdir "${LOGDIR}" --host "${HOST}" --port "${PORT}"
