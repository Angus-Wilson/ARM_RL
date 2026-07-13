#!/usr/bin/env python3
"""YAML 驱动的 Savvy 左臂抓取放置 PPO 训练入口。"""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from env.tasks.savvy_vec_env import SavvyVecEnv
from rsl_rl.runners import OnPolicyRunner
from src.configuration.config import load_yaml_mapping, require_positive, validate_schema
from src.configuration.train_cfg import EnvCfg


TRAIN_SCHEMA = {
    "paths": {"output_dir": None, "resume_checkpoint": None, "timestamped_run": None},
    "experiment": {"name": None, "seed": None, "device": None},
    "task": {"environment_name": None, "task_name": None, "task_id": None},
    "observation": {"state_dim": None},
    "action": {"action_dim": None, "control_mode": None, "action_scale": None},
    "environment": {
        "num_envs": None, "episode_length_s": None,
        "cube_center_x": None, "cube_center_y": None,
        "goal_center_x": None, "goal_center_y": None,
        "cube_xy_jitter": None, "goal_xy_jitter": None, "home_joint_jitter": None,
    },
    "robot": {"name": None, "controlled_arm": None, "locked_arm": None},
    "controller": {"control_frequency": None, "simulation_frequency": None},
    "policy": {"actor_observation": None, "critic_observation": None},
    "training": {
        "max_iterations": None, "num_steps_per_env": None, "checkpoint_interval": None,
        "check_for_nan": None, "multi_gpu": None, "torch_compile_mode": None,
    },
    "actor": {"class_name": None, "hidden_dims": None, "activation": None, "distribution": {"class_name": None, "init_std": None, "std_range": None}},
    "critic": {"class_name": None, "hidden_dims": None, "activation": None},
    "ppo": {
        "class_name": None, "num_learning_epochs": None, "num_mini_batches": None,
        "clip_param": None, "gamma": None, "lam": None, "value_loss_coef": None,
        "entropy_coef": None, "learning_rate": None, "max_grad_norm": None,
        "use_clipped_value_loss": None, "normalize_advantage_per_mini_batch": None,
        "schedule": None, "desired_kl": None, "rnd_cfg": None, "symmetry_cfg": None,
    },
    "reward": {"carry_action_scale_multiplier": None, "success_reward": None, "time_penalty": None, "limit_penalty_coef": None},
}


def load_yaml_config(path: str) -> dict[str, Any]:
    return load_yaml_mapping(path)


def validate_training_config(config: dict[str, Any]) -> None:
    validate_schema(config, TRAIN_SCHEMA)
    if config["task"]["environment_name"] != "savvy_tabletop":
        raise ValueError("无效配置字段 task.environment_name: 仅支持 savvy_tabletop")
    if config["task"]["task_name"] != "left_arm_grasp_place":
        raise ValueError("无效配置字段 task.task_name: 仅支持 left_arm_grasp_place")
    if config["action"]["control_mode"] != "joint_position_delta":
        raise ValueError("无效配置字段 action.control_mode: 仅支持 joint_position_delta")
    if config["observation"]["state_dim"] != 31:
        raise ValueError("无效配置字段 observation.state_dim: 当前环境必须为 31")
    if config["action"]["action_dim"] != 7:
        raise ValueError("无效配置字段 action.action_dim: 当前环境必须为 7")
    for path, value in (
        ("environment.num_envs", config["environment"]["num_envs"]),
        ("training.max_iterations", config["training"]["max_iterations"]),
        ("training.num_steps_per_env", config["training"]["num_steps_per_env"]),
        ("training.checkpoint_interval", config["training"]["checkpoint_interval"]),
        ("action.action_scale", config["action"]["action_scale"]),
        ("ppo.learning_rate", config["ppo"]["learning_rate"]),
    ):
        require_positive(value, path)
    controller = config["controller"]
    if controller["simulation_frequency"] % controller["control_frequency"]:
        raise ValueError("controller.simulation_frequency 必须是 controller.control_frequency 的整数倍")
    if config["experiment"]["device"] not in {"cpu", "cuda"}:
        raise ValueError("无效配置字段 experiment.device: 仅支持 cpu 或 cuda")
    resume = config["paths"]["resume_checkpoint"]
    if resume is not None and not Path(resume).is_file():
        raise FileNotFoundError(f"配置路径不存在: paths.resume_checkpoint={resume}")
    Path(config["paths"]["output_dir"]).mkdir(parents=True, exist_ok=True)


def make_train_cfg(config: dict[str, Any]) -> dict[str, Any]:
    training, policy, actor, critic, ppo = (
        config["training"], config["policy"], config["actor"], config["critic"], config["ppo"],
    )
    return {
        "num_steps_per_env": training["num_steps_per_env"],
        "save_interval": training["checkpoint_interval"],
        "check_for_nan": training["check_for_nan"],
        "multi_gpu": training["multi_gpu"],
        "torch_compile_mode": training["torch_compile_mode"],
        "obs_groups": {"actor": [policy["actor_observation"]], "critic": [policy["critic_observation"]]},
        "algorithm": ppo,
        "actor": {
            "class_name": actor["class_name"], "hidden_dims": actor["hidden_dims"], "activation": actor["activation"],
            "distribution_cfg": actor["distribution"],
        },
        "critic": critic,
    }


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Savvy 左臂抓取放置 PPO 训练")
    parser.add_argument("--config", default="configs/train_rl.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    validate_training_config(config)
    experiment, paths, environment = config["experiment"], config["paths"], config["environment"]
    if experiment["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("experiment.device=cuda，但当前 PyTorch 未检测到可用 CUDA")
    set_seed(experiment["seed"])

    env_cfg = EnvCfg(
        num_envs=environment["num_envs"], action_scale=config["action"]["action_scale"],
        seed=experiment["seed"], control_freq=config["controller"]["control_frequency"],
        sim_freq=config["controller"]["simulation_frequency"], obs_dim=config["observation"]["state_dim"],
        act_dim=config["action"]["action_dim"], episode_length_s=environment["episode_length_s"],
        cube_center_x=environment["cube_center_x"], cube_center_y=environment["cube_center_y"],
        goal_center_x=environment["goal_center_x"], goal_center_y=environment["goal_center_y"],
        cube_xy_jitter=environment["cube_xy_jitter"], goal_xy_jitter=environment["goal_xy_jitter"],
        home_joint_jitter=environment["home_joint_jitter"],
        carry_action_scale_multiplier=config["reward"]["carry_action_scale_multiplier"],
        success_reward=config["reward"]["success_reward"], time_penalty=config["reward"]["time_penalty"],
        limit_penalty_coef=config["reward"]["limit_penalty_coef"],
    )
    train_cfg = make_train_cfg(config)
    env = SavvyVecEnv(cfg=env_cfg, device=experiment["device"])
    log_dir = Path(paths["output_dir"]) / experiment["name"]
    if paths["timestamped_run"]:
        log_dir /= datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir.mkdir(parents=True, exist_ok=True)
    runner = OnPolicyRunner(env, train_cfg, log_dir=str(log_dir), device=experiment["device"])
    if paths["resume_checkpoint"] is not None:
        runner.load(paths["resume_checkpoint"])
        print(f"加载 checkpoint: {paths['resume_checkpoint']}")
    print(f"随机种子: {experiment['seed']}")
    print(f"创建环境: {environment['num_envs']} envs, action_scale={config['action']['action_scale']}, episode={env_cfg.episode_length_s}s")
    print(f"训练目录: {log_dir}")
    runner.learn(num_learning_iterations=config["training"]["max_iterations"], init_at_random_ep_len=True)


if __name__ == "__main__":
    main()
