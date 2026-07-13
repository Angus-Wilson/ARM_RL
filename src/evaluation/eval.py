#!/usr/bin/env python3
"""
评估/可视化 — 加载 rsl_rl 2.3+ 训练的策略，在 MuJoCo viewer 中回放

当前任务：左臂 7-DoF 桌面抓取并放置木块。
本脚本直接复用训练环境 SavvyVecEnv(num_envs=1)，因此观测/动作维度、
抓取逻辑、奖励与训练完全一致，不会再出现 eval 与训练环境不同步的问题。

用法：
  bash scripts/eval.sh

所有评估参数均由 configs/eval.yaml 管理。
"""

import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
import mujoco
import mujoco.viewer
import yaml
from tensordict import TensorDict

from rsl_rl.models import MLPModel

from src.configuration.config import load_yaml_mapping, require_positive, validate_schema
from src.configuration.train_cfg import EnvCfg
from env.tasks.savvy_vec_env import SavvyVecEnv



EVAL_SCHEMA = {
    "paths": {"policy_checkpoint": None, "output_dir": None},
    "experiment": {"seed": None, "device": None},
    "task": {"environment_name": None, "task_name": None, "task_id": None},
    "observation": {"state_dim": None},
    "action": {"action_dim": None, "control_mode": None, "action_scale": None},
    "environment": {"episode_length_s": None, "cube_center_x": None, "cube_center_y": None, "goal_center_x": None, "goal_center_y": None, "cube_xy_jitter": None, "goal_xy_jitter": None, "home_joint_jitter": None},
    "robot": {"name": None, "controlled_arm": None, "locked_arm": None},
    "controller": {"control_frequency": None, "simulation_frequency": None},
    "reward": {"carry_action_scale_multiplier": None, "success_reward": None, "time_penalty": None, "limit_penalty_coef": None},
    "evaluation": {"episodes": None, "render": None, "video": {"enabled": None, "width": None, "height": None, "fps": None}},
}


def validate_evaluation_config(config: dict) -> None:
    validate_schema(config, EVAL_SCHEMA)
    if config["task"]["environment_name"] != "savvy_tabletop":
        raise ValueError("无效配置字段 task.environment_name: 仅支持 savvy_tabletop")
    if config["task"]["task_name"] != "left_arm_grasp_place":
        raise ValueError("无效配置字段 task.task_name: 仅支持 left_arm_grasp_place")
    if config["action"]["control_mode"] != "joint_position_delta":
        raise ValueError("无效配置字段 action.control_mode: 仅支持 joint_position_delta")
    if config["observation"]["state_dim"] != 31 or config["action"]["action_dim"] != 7:
        raise ValueError("observation.state_dim 必须为 31，action.action_dim 必须为 7")
    require_positive(config["evaluation"]["episodes"], "evaluation.episodes")
    for key in ("width", "height", "fps"):
        require_positive(config["evaluation"]["video"][key], f"evaluation.video.{key}")
    if config["controller"]["simulation_frequency"] % config["controller"]["control_frequency"]:
        raise ValueError("controller.simulation_frequency 必须是 controller.control_frequency 的整数倍")
    if config["experiment"]["device"] not in {"cpu", "cuda"}:
        raise ValueError("无效配置字段 experiment.device")
    if not Path(config["paths"]["policy_checkpoint"]).is_file():
        raise FileNotFoundError(f"配置路径不存在: paths.policy_checkpoint={config['paths']['policy_checkpoint']}")
    Path(config["paths"]["output_dir"]).mkdir(parents=True, exist_ok=True)


def infer_dims_from_checkpoint(actor_sd: dict) -> tuple[int, int, list[int]]:
    """从 actor_state_dict 推断 obs_dim / act_dim / hidden_dims。

    MLP 权重命名为 mlp.{0,2,4,...}.weight。
      - 第一层输入 = obs_dim
      - 最后一层输出 = act_dim
      - 中间层大小 = hidden_dims
    """
    weight_keys = sorted(
        [k for k in actor_sd if k.startswith("mlp.") and k.endswith(".weight")],
        key=lambda k: int(k.split(".")[1]),
    )
    shapes = [tuple(actor_sd[k].shape) for k in weight_keys]  # [(out, in), ...]
    obs_dim = shapes[0][1]
    act_dim = shapes[-1][0]
    hidden_dims = [s[0] for s in shapes[:-1]]
    return obs_dim, act_dim, hidden_dims


def load_actor(checkpoint: str, device: str) -> tuple[MLPModel, int, int]:
    """加载 rsl_rl 2.3+ checkpoint 中的 actor，网络结构从权重自动推断。"""
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    if "actor_state_dict" not in ckpt:
        raise KeyError(
            f"checkpoint 缺少 'actor_state_dict'，实际 keys: {list(ckpt.keys())}"
        )
    actor_sd = ckpt["actor_state_dict"]

    obs_dim, act_dim, hidden_dims = infer_dims_from_checkpoint(actor_sd)

    dummy_obs = TensorDict({"policy": torch.zeros(1, obs_dim)}, batch_size=[1])
    actor = MLPModel(
        obs=dummy_obs,
        obs_groups={"actor": ["policy"]},
        obs_set="actor",
        output_dim=act_dim,
        hidden_dims=hidden_dims,
        activation="elu",
        distribution_cfg={
            "class_name": "rsl_rl.modules.GaussianDistribution",
            "init_std": 1.0,
        },
    )
    actor.load_state_dict(actor_sd, strict=True)
    actor.to(device)
    actor.eval()
    print(f"模型加载: {checkpoint}")
    print(f"  推断维度: obs={obs_dim}, act={act_dim}, hidden={hidden_dims}")
    return actor, obs_dim, act_dim



class Mp4Writer:
    """将 MuJoCo RGB 帧通过系统 ffmpeg 编码为 MP4。"""

    def __init__(self, path: Path, width: int, height: int, fps: int):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._process = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> None:
        if self._process.stdin is None:
            raise RuntimeError("MP4 编码器输入已关闭")
        self._process.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())

    def close(self) -> None:
        if self._process.stdin is not None:
            self._process.stdin.close()
            self._process.stdin = None
        return_code = self._process.wait()
        stderr = b"" if self._process.stderr is None else self._process.stderr.read()
        if return_code != 0:
            raise RuntimeError(f"MP4 编码失败: {self.path}\n{stderr.decode('utf-8', errors='replace')}")


def _video_dir(checkpoint: str, output_root: str) -> Path:
    checkpoint_path = Path(checkpoint)
    experiment = checkpoint_path.parent.parent.name if checkpoint_path.parent.parent.name else "unknown_experiment"
    eval_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return Path(output_root) / experiment / eval_id / "videos"


def main():
    parser = argparse.ArgumentParser(description="左臂桌面抓取任务 — 策略评估/可视化")
    parser.add_argument(
        "--config", type=str, default="configs/eval.yaml",
        help="训练时使用的 YAML；任务位置和 episode 时长必须一致。",
    )
    args = parser.parse_args()

    config = load_yaml_mapping(args.config)
    validate_evaluation_config(config)
    paths, experiment, environment = config["paths"], config["experiment"], config["environment"]
    checkpoint = paths["policy_checkpoint"]
    device = experiment["device"]
    episodes = config["evaluation"]["episodes"]
    render = config["evaluation"]["render"]
    video_cfg = config["evaluation"]["video"]
    record_video = video_cfg["enabled"]
    video_width = video_cfg["width"]
    video_height = video_cfg["height"]
    video_fps = video_cfg["fps"]

    # 加载策略（结构从 checkpoint 自动推断，与训练一致）
    actor, obs_dim, act_dim = load_actor(checkpoint, device)

    # 复用训练环境（单环境），保证任务逻辑完全一致
    env_cfg = EnvCfg(
        num_envs=1,
        action_scale=config["action"]["action_scale"], seed=experiment["seed"],
        control_freq=config["controller"]["control_frequency"], sim_freq=config["controller"]["simulation_frequency"],
        obs_dim=config["observation"]["state_dim"], act_dim=config["action"]["action_dim"],
        episode_length_s=environment["episode_length_s"], cube_xy_jitter=environment["cube_xy_jitter"],
        goal_xy_jitter=environment["goal_xy_jitter"], home_joint_jitter=environment["home_joint_jitter"],
        cube_center_x=environment["cube_center_x"], cube_center_y=environment["cube_center_y"],
        goal_center_x=environment["goal_center_x"], goal_center_y=environment["goal_center_y"],
        carry_action_scale_multiplier=config["reward"]["carry_action_scale_multiplier"],
        success_reward=config["reward"]["success_reward"], time_penalty=config["reward"]["time_penalty"],
        limit_penalty_coef=config["reward"]["limit_penalty_coef"],
    )
    assert env_cfg.obs_dim == obs_dim, (
        f"环境 obs_dim={env_cfg.obs_dim} 与 checkpoint obs_dim={obs_dim} 不一致"
    )
    assert env_cfg.act_dim == act_dim, (
        f"环境 act_dim={env_cfg.act_dim} 与 checkpoint act_dim={act_dim} 不一致"
    )
    env = SavvyVecEnv(cfg=env_cfg, device=device)
    print(
        f"评估任务: episode={env_cfg.episode_length_s}s, "
        f"cube=({env_cfg.cube_center_x:.2f}, {env_cfg.cube_center_y:.2f}), "
        f"goal=({env_cfg.goal_center_x:.2f}, {env_cfg.goal_center_y:.2f}), "
        f"jitter={env_cfg.cube_xy_jitter:.3f}/{env_cfg.goal_xy_jitter:.3f}m"
    )

    # viewer 直接绑定环境内部的 MuJoCo model/data；视频使用独立离屏渲染器。
    viewer = None
    if render:
        viewer = mujoco.viewer.launch_passive(env.model, env.datas[0])
    renderer = mujoco.Renderer(env.model, height=video_height, width=video_width) if record_video else None
    video_dir = _video_dir(checkpoint, paths["output_dir"]) if record_video else None
    if video_dir is not None:
        print(f"评估视频: {video_dir}（共 {episodes} 个 MP4）")

    obs_td, _ = env.reset()

    ep_rewards = []
    ep_success = 0
    ep_reward = 0.0
    ep_idx = 0
    grasped_this_ep = False
    episode_step = 0
    frame_stride = max(1, round(env_cfg.control_freq / video_fps)) if record_video else 1
    writer = None

    def open_writer(index: int):
        if renderer is None or video_dir is None:
            return None
        new_writer = Mp4Writer(video_dir / f"episode_{index:03d}.mp4", video_width, video_height, video_fps)
        renderer.update_scene(env.datas[0])
        new_writer.write(renderer.render())
        return new_writer

    if record_video:
        writer = open_writer(1)

    while ep_idx < episodes:
        obs = obs_td["policy"].to(device)
        with torch.no_grad():
            # 确定性输出（评估不采样）
            action = actor.forward(
                TensorDict({"policy": obs}, batch_size=[obs.shape[0]])
            )
        action = torch.clamp(action, -1.0, 1.0)

        obs_td, rewards, dones, extras = env.step(action)
        ep_reward += float(rewards[0].item())
        if bool(extras["grasped"][0].item()):
            grasped_this_ep = True

        episode_step += 1
        if writer is not None and episode_step % frame_stride == 0:
            renderer.update_scene(env.datas[0])
            writer.write(renderer.render())

        if viewer is not None:
            viewer.sync()
            time.sleep(0.02)

        if bool(dones[0].item()):
            # 环境成功后会立即 reset，故必须读取 step 时保存的 success event，
            # 不能再用 reset 后新 episode 的 cube/goal 距离判定。
            success = bool(extras["successes"][0].item())
            ep_success += int(success)
            ep_rewards.append(ep_reward)
            print(
                f"  ep {ep_idx + 1:3d} | reward {ep_reward:8.1f} | "
                f"grasped {str(grasped_this_ep):5s} | "
                f"{'SUCCESS' if success else '-'}"
            )
            if writer is not None:
                writer.close()
                print(f"    视频: {writer.path}")
            ep_reward = 0.0
            grasped_this_ep = False
            ep_idx += 1
            episode_step = 0
            if record_video and ep_idx < episodes:
                writer = open_writer(ep_idx + 1)

    print(f"\n{'=' * 50}")
    print(f"  成功率: {ep_success}/{episodes} ({100 * ep_success / episodes:.0f}%)")
    print(f"  平均奖励: {np.mean(ep_rewards):.1f}")

    if renderer is not None:
        renderer.close()
    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    main()
