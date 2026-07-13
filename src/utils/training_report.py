"""
训练指标导出 — 把 TensorBoard 的 tfevents 转成 AI / 人都易读的文件。

正式入口通过 YAML 选择已有 run，并在该 run 目录生成：

  training_report.json        —— 结构化汇总：配置快照 + 每个标量的完整时间序列
                          + 首/末/最优值 + 简单趋势分析（供 AI 快速读懂训练走向）
  training_report.csv         —— 所有标量按 step 对齐的宽表（方便表格/绘图工具）
  training_report.md      —— 人类可读的一页式总结（关键指标 + 自动诊断提示）

设计目标：不依赖打开 TensorBoard，直接读文件就能分析"训练学没学起来、
LR 有没有塌、reward 趋势、抓取/成功率变化"等问题。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.configuration.config import validate_schema


def _read_scalars(log_dir: str) -> dict[str, list[tuple[int, float]]]:
    """从 tfevents 读取所有标量，返回 {tag: [(step, value), ...]}。"""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    acc = EventAccumulator(log_dir, size_guidance={"scalars": 0})
    acc.Reload()
    out: dict[str, list[tuple[int, float]]] = {}
    for tag in acc.Tags().get("scalars", []):
        out[tag] = [(int(e.step), float(e.value)) for e in acc.Scalars(tag)]
    return out


def _trend(values: list[float]) -> dict[str, Any]:
    """对一条时间序列做轻量趋势分析，帮助快速判断走向。"""
    if not values:
        return {"n": 0}
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    # 用后 1/4 与前 1/4 的均值差判断整体方向
    q = max(1, n // 4)
    head = float(arr[:q].mean())
    tail = float(arr[-q:].mean())
    # 线性斜率（对 step 归一化）
    if n >= 2:
        x = np.arange(n, dtype=np.float64)
        slope = float(np.polyfit(x, arr, 1)[0])
    else:
        slope = 0.0
    delta = tail - head
    if abs(delta) < 1e-9:
        direction = "flat"
    else:
        direction = "up" if delta > 0 else "down"
    return {
        "n": n,
        "first": float(arr[0]),
        "last": float(arr[-1]),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "head_quarter_mean": head,
        "tail_quarter_mean": tail,
        "head_to_tail_delta": delta,
        "slope_per_iter": slope,
        "direction": direction,
    }


def _auto_diagnose(scalars: dict[str, list[tuple[int, float]]]) -> list[str]:
    """基于常见 PPO 失败模式给出自动提示，纯启发式，供人/AI 参考。"""
    notes: list[str] = []

    def vals(tag: str) -> list[float]:
        return [v for _, v in scalars.get(tag, [])]

    lr = vals("Loss/learning_rate")
    if lr:
        if lr[-1] <= 1e-6:
            notes.append(
                f"学习率已塌到 ~{lr[-1]:.2e}（末值），网络基本停止更新。"
                "若用 adaptive schedule，考虑改 fixed 或调大 desired_kl。"
            )
        elif lr[-1] < lr[0] * 0.1:
            notes.append(
                f"学习率从 {lr[0]:.2e} 大幅下降到 {lr[-1]:.2e}，可能被自适应策略过度削减。"
            )

    std = vals("Policy/mean_std")
    if len(std) >= 4:
        t = _trend(std)
        if t["direction"] == "up" and t["head_to_tail_delta"] > 0.05:
            notes.append(
                "动作 std 在上升，策略越来越随机（正常应缓慢下降），"
                "通常意味着没学到有效信号或探索发散。"
            )

    rew = vals("Train/mean_reward")
    if len(rew) >= 4:
        t = _trend(rew)
        notes.append(
            f"mean_reward 趋势: {t['direction']} "
            f"(首 {t['first']:.2f} → 末 {t['last']:.2f}, 斜率 {t['slope_per_iter']:.4f}/iter)。"
        )

    ep_len = vals("Train/mean_episode_length")
    if ep_len:
        last = ep_len[-1]
        mx = max(ep_len)
        if abs(last - mx) < 1e-6 and last > 1:
            notes.append(
                f"episode 长度始终顶格 (~{last:.0f})，没有提前成功结束——"
                "任务可能从未达成（够不到/抓不到）。"
            )

    # 任务指标 tag 无 Episode/ 前缀（含 '/' 的 key 由 rsl_rl 直接写原名）
    succ = vals("task/success_rate")
    if succ:
        notes.append(f"成功率末值 {succ[-1]:.3f}，最高 {max(succ):.3f}。")
    grasp = vals("task/grasp_rate")
    if grasp:
        notes.append(f"抓取率末值 {grasp[-1]:.3f}，最高 {max(grasp):.3f}。")
    dropped = vals("task/cube_dropped_rate")
    if dropped and max(dropped) > 0.5:
        notes.append(f"木块掉落率偏高（最高 {max(dropped):.3f}），检查桌面/木块高度或抓取逻辑。")

    # 阶段占比：判断卡在哪个阶段
    carry = vals("stage/carry_frac")
    placed = vals("stage/placed_frac")
    if carry and placed:
        notes.append(
            f"阶段占比末值：搬运中 {carry[-1]:.2f} / 已放置 {placed[-1]:.3f}。"
            + ("搬运中占比高但放置率低 → 抓到后送不到盘子。" if carry[-1] > 0.1 and placed[-1] < 0.05 else "")
        )
    # 搬运中木块到盘子的距离趋势
    cg = vals("task/dist_cube_to_goal_grasped")
    if len(cg) >= 4:
        t = _trend([x for x in cg if x > 0])
        if t.get("n", 0) >= 4:
            notes.append(
                f"搬运中 cube→盘子距离趋势: {t['direction']} "
                f"(末 {t['last']:.3f})。持平/上升说明搬运没学会。"
            )
    # 奖励分解：末值各项贡献
    parts = []
    for k in ['reach', 'carry_base', 'carry_progress', 'carry_shape', 'place', 'penalty']:
        v = vals(f"reward/{k}")
        if v:
            parts.append(f"{k}={v[-1]:.3f}")
    if parts:
        notes.append("奖励分解(末值均值): " + ", ".join(parts))

    if not notes:
        notes.append("未触发已知失败模式的启发式提示。")
    return notes


def export_training_report(
    log_dir: str,
    run_config: dict | None = None,
    extra_info: dict | None = None,
) -> dict:
    """把一次训练的指标写入该 run 内的 training_report.json / training_report.csv / training_report.md。

    返回写出的汇总 dict（也即 training_report.json 的内容）。
    """
    scalars = _read_scalars(log_dir)

    # 汇总每条标量的时间序列 + 趋势
    series: dict[str, Any] = {}
    for tag, pairs in scalars.items():
        steps = [s for s, _ in pairs]
        values = [v for _, v in pairs]
        series[tag] = {
            "steps": steps,
            "values": values,
            "stats": _trend(values),
        }

    summary = {
        "log_dir": os.path.abspath(log_dir),
        "config": run_config or {},
        "extra_info": extra_info or {},
        "num_scalars": len(scalars),
        "scalar_tags": sorted(scalars.keys()),
        "diagnosis": _auto_diagnose(scalars),
        "series": series,
    }

    output_path = os.path.abspath(log_dir)

    # training_report.json
    json_path = os.path.join(output_path, "training_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # training_report.csv（按 step 对齐的宽表）
    _write_csv(os.path.join(output_path, "training_report.csv"), scalars)

    # training_report.md（人类可读）
    _write_markdown(os.path.join(output_path, "training_report.md"), summary)

    return summary


def _write_csv(path: str, scalars: dict[str, list[tuple[int, float]]]) -> None:
    # 收集所有出现过的 step
    all_steps = sorted({s for pairs in scalars.values() for s, _ in pairs})
    tags = sorted(scalars.keys())
    lookup = {tag: dict(pairs) for tag, pairs in scalars.items()}
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step"] + tags)
        for step in all_steps:
            row = [step]
            for tag in tags:
                v = lookup[tag].get(step, "")
                row.append(v)
            writer.writerow(row)


def _write_markdown(path: str, summary: dict) -> None:
    lines: list[str] = []
    lines.append("# 训练运行总结\n")
    lines.append(f"- 日志目录: `{summary['log_dir']}`")
    if summary.get("config"):
        cfg = summary["config"]
        keys = ["name", "num_envs", "max_iter", "action_scale", "device"]
        parts = [f"{k}={cfg[k]}" for k in keys if k in cfg]
        if parts:
            lines.append(f"- 配置: {', '.join(parts)}")
    lines.append(f"- 标量数量: {summary['num_scalars']}\n")

    lines.append("## 自动诊断\n")
    for note in summary["diagnosis"]:
        lines.append(f"- {note}")
    lines.append("")

    lines.append("## 关键指标（首值 → 末值 | 最优）\n")
    key_tags = [
        "Train/mean_reward",
        "Train/mean_episode_length",
        "Loss/learning_rate",
        "Policy/mean_std",
        "task/success_rate",
        "task/grasp_rate",
        "task/dist_tcp_to_cube",
        "task/dist_cube_to_goal",
        "task/cube_dropped_rate",
    ]
    lines.append("| 指标 | 首值 | 末值 | 最小 | 最大 | 趋势 |")
    lines.append("|------|------|------|------|------|------|")
    for tag in key_tags:
        s = summary["series"].get(tag)
        if not s:
            continue
        st = s["stats"]
        lines.append(
            f"| {tag} | {st['first']:.4f} | {st['last']:.4f} | "
            f"{st['min']:.4f} | {st['max']:.4f} | {st['direction']} |"
        )
    lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _has_events(log_dir: Path) -> bool:
    return any(path.name.startswith("events.out.tfevents") for path in log_dir.iterdir())


def _export_one(run_dir: Path, metadata: dict | None = None) -> bool:
    if not run_dir.is_dir():
        print(f"[skip] 不是目录: {run_dir}")
        return False
    if not _has_events(run_dir):
        print(f"[skip] 没有 tfevents 文件: {run_dir}")
        return False
    summary = export_training_report(str(run_dir), run_config=metadata)
    print(f"[ok] {run_dir} -> training_report.json / training_report.csv / training_report.md")
    for note in summary.get("diagnosis", []):
        print(f"       - {note}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="从 YAML 配置生成 TensorBoard 训练报告")
    parser.add_argument("--config", default="configs/training_report.yaml")
    args = parser.parse_args()

    config_path = Path(args.config)
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    if not isinstance(config, dict):
        raise ValueError(f"配置必须是 YAML mapping: {config_path}")

    validate_schema(config, {"paths": {"run_dir": None, "runs_root": None}, "report": {"mode": None, "metadata": None}})
    mode = str(config["report"]["mode"])
    runs_root_raw = config["paths"]["runs_root"]
    if not isinstance(runs_root_raw, str):
        raise ValueError("paths.runs_root 必须是字符串路径")
    runs_root = Path(runs_root_raw)
    if not runs_root.is_dir():
        raise ValueError(f"runs_root 不存在或不是目录: {runs_root}")

    metadata = config["report"]["metadata"]
    if not isinstance(metadata, dict):
        raise ValueError("metadata 必须是 YAML mapping")

    if mode == "single":
        run_dir = config["paths"]["run_dir"]
        if not isinstance(run_dir, str) or not run_dir:
            raise ValueError("mode: single 时必须设置 run_dir")
        if not _export_one(Path(run_dir), metadata or None):
            raise SystemExit(1)
        return

    if mode == "all":
        run_dirs = sorted({path.parent for path in runs_root.rglob("events.out.tfevents*")})
        exported = sum(_export_one(path, metadata or None) for path in run_dirs)
        if not exported:
            raise SystemExit("没有找到包含 tfevents 的 run 目录")
        return

    raise ValueError("mode 只能是 single 或 all")


if __name__ == "__main__":
    main()
