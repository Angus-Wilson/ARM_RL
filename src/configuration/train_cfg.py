"""
训练配置 — 环境配置 dataclass

rsl_rl 2.3+ 的 runner/algorithm/policy 配置已改为 plain dict，
在 src/train.py 的 make_train_cfg() 中直接构造。
这里只保留环境配置。
"""

from dataclasses import dataclass


@dataclass
class EnvCfg:
    num_envs: int = 4096
    control_freq: int = 50         # Hz
    sim_freq: int = 500            # Hz (10 substeps per control step)
    episode_length_s: float = 5.0  # 秒
    # 0.05 时诊断显示 IK 归一化控制最小只能到 0.0364m，永远够不到 0.035 抓取阈值
    # （动作被 clip 后在木块附近过冲振荡）。提到 0.07 后 IK 第49步即可触发抓取，
    # 给 RL 留出足够的动作/时间预算完成精确对准。
    action_scale: float = 0.07     # rad/step
    reach_threshold: float = 0.02  # m (成功判定)
    collision_threshold: float = 0.10  # m (碰撞惩罚阈值)

    seed: int = 42                 # 环境随机种子（木块/目标点/初始姿态扰动）

    # 课程学习参数。阶段 1 使用很小扰动先收敛完整抓取-搬运轨迹；阶段 2 再扩大。
    cube_xy_jitter: float = 0.10   # m，木块初始 xy 坐标的均匀扰动半径
    goal_xy_jitter: float = 0.10   # m，目标 xy 坐标的均匀扰动半径
    home_joint_jitter: float = 0.05  # rad，预备姿态的关节扰动半径
    cube_center_x: float = 0.30
    cube_center_y: float = 0.35
    goal_center_x: float = 0.45
    goal_center_y: float = 0.38
    carry_action_scale_multiplier: float = 1.75
    success_reward: float = 8.0
    time_penalty: float = -0.01
    limit_penalty_coef: float = 0.005

    # 观测 31 维：qpos_l(7)+qvel_l(7)+(cube-tcp)(3)+(goal-cube)(3)
    #            +(goal-tcp)(3)+last_actions(7)+grasped_flag(1)
    obs_dim: int = 31
    act_dim: int = 7
