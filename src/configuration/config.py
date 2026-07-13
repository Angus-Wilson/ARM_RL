"""YAML 配置加载与严格字段校验。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml_mapping(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    if not isinstance(config, dict):
        raise ValueError(f"配置必须是 YAML mapping: {config_path}")
    return config


def validate_schema(value: Any, schema: dict[str, Any], path: str = "") -> None:
    if not isinstance(value, dict):
        raise ValueError(f"配置字段必须是 mapping: {path or '<root>'}")
    actual = set(value)
    expected = set(schema)
    unknown = sorted(actual - expected)
    missing = sorted(expected - actual)
    if unknown:
        raise ValueError(f"未知配置字段: {path + '.' if path else ''}{unknown[0]}")
    if missing:
        raise ValueError(f"缺少配置字段: {path + '.' if path else ''}{missing[0]}")
    for key, child_schema in schema.items():
        if isinstance(child_schema, dict):
            validate_schema(value[key], child_schema, f"{path}.{key}" if path else key)


def require_positive(value: int | float, path: str) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"配置字段必须为正数: {path}")
