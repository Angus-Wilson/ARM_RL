#!/usr/bin/env python3
"""
导出 ONNX — 从 rsl_rl 2.3+ checkpoint 导出 actor 网络（确定性策略）

当前任务：左臂 7-DoF 桌面抓取。网络结构（obs/act/hidden_dims）
从 checkpoint 权重自动推断，因此无需手写维度，改配置也不会导出出错。

用法：
  uv run python -m sim2real.export.export_onnx --checkpoint runs/left_arm_grasp/<时间戳>/model_2000.pt
  uv run python -m sim2real.export.export_onnx --checkpoint runs/left_arm_grasp/<时间戳>/model_2000.pt --output policy.onnx
"""

import argparse
from pathlib import Path

import torch
from src.configuration.config import load_yaml_mapping, require_positive, validate_schema
from tensordict import TensorDict

from rsl_rl.models import MLPModel


def infer_dims_from_checkpoint(actor_sd: dict) -> tuple[int, int, list[int]]:
    """从 actor_state_dict 推断 obs_dim / act_dim / hidden_dims。"""
    weight_keys = sorted(
        [k for k in actor_sd if k.startswith("mlp.") and k.endswith(".weight")],
        key=lambda k: int(k.split(".")[1]),
    )
    shapes = [tuple(actor_sd[k].shape) for k in weight_keys]  # [(out, in), ...]
    obs_dim = shapes[0][1]
    act_dim = shapes[-1][0]
    hidden_dims = [s[0] for s in shapes[:-1]]
    return obs_dim, act_dim, hidden_dims


def main():
    parser = argparse.ArgumentParser(description="导出左臂抓取策略为 ONNX")
    parser.add_argument("--config", default="sim2real/configs/export_onnx.yaml")
    args = parser.parse_args()
    config = load_yaml_mapping(args.config)
    validate_schema(config, {"paths": {"policy_checkpoint": None, "output_path": None}, "experiment": {"device": None}, "export": {"opset_version": None}})
    checkpoint = config["paths"]["policy_checkpoint"]
    output = config["paths"]["output_path"]
    device = config["experiment"]["device"]
    opset_version = config["export"]["opset_version"]
    if device != "cpu":
        raise ValueError("experiment.device 必须为 cpu")
    require_positive(opset_version, "export.opset_version")
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(f"配置路径不存在: paths.policy_checkpoint={checkpoint}")
    Path(output).parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    if "actor_state_dict" not in ckpt:
        raise KeyError(f"checkpoint 缺少 'actor_state_dict'，实际 keys: {list(ckpt.keys())}")
    actor_sd = ckpt["actor_state_dict"]
    obs_dim, act_dim, hidden_dims = infer_dims_from_checkpoint(actor_sd)
    dummy_obs = TensorDict({"policy": torch.zeros(1, obs_dim)}, batch_size=[1])
    actor = MLPModel(obs=dummy_obs, obs_groups={"actor": ["policy"]}, obs_set="actor", output_dim=act_dim, hidden_dims=hidden_dims, activation="elu", distribution_cfg={"class_name": "rsl_rl.modules.GaussianDistribution", "init_std": 1.0})
    actor.load_state_dict(actor_sd, strict=True)
    actor.eval()

    class ActorWrapper(torch.nn.Module):
        def __init__(self, mlp):
            super().__init__()
            self.mlp = mlp
        def forward(self, obs):
            return self.mlp(obs)

    wrapper = ActorWrapper(actor.mlp)
    torch.onnx.export(wrapper, torch.zeros(1, obs_dim), output, input_names=["obs"], output_names=["action"], opset_version=opset_version, dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}})
    print(f"ONNX 导出: {output}")
    print(f"  输入: obs [{obs_dim}]")
    print(f"  输出: action [{act_dim}]")
    print(f"  隐藏层: {hidden_dims}")


if __name__ == "__main__":
    main()
