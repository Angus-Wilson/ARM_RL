"""
Savvy 双臂向量化环境 — 适配 rsl_rl 2.3+ 的 VecEnv 接口

rsl_rl 2.3+ 的 OnPolicyRunner 期望环境有以下属性和方法：
  - env.num_envs: int
  - env.num_actions: int
  - env.max_episode_length: int
  - env.episode_length_buf: torch.Tensor
  - env.device: str
  - env.cfg: object
  - env.get_observations() → TensorDict (batch_size=[num_envs], keys={"policy": (num_envs, obs_dim)})
  - env.step(actions) → (TensorDict, rewards, dones, extras)
      extras = {'time_outs': tensor, 'log': {}}

本环境用 MuJoCo **CPU 串行仿真**（每个环境一个 MjData，用 Python for 循环逐个
mj_step）+ torch tensor 输出，实现一个左臂桌面抓取与放置任务。

由于是 CPU 串行仿真：
  - num_envs 越大，每步耗时线性增长；不适合像 GPU 并行环境那样用几千个 env
  - 显存占用只有几百 MB（仅用于很小的 MLP 策略），与 num_envs 基本无关

任务要点（观测 31 维 / 动作 7 维）：
  - 只控制左臂 7 个关节；右臂 ctrl 锁定在当前位置不动
  - 磁吸抓取：TCP 距木块 < SUCTION_THR 即吸附，木块瞬移到 TCP 正下方跟随
    （避免实体 TCP 撞飞自由木块）
  - 放置：木块被搬到盘子(target)半径内即释放、判定成功
"""

import os
from collections import deque
import numpy as np
import torch
import mujoco
from tensordict import TensorDict

from src.configuration.train_cfg import EnvCfg


class SavvyVecEnv:
    """左臂 7-DoF 桌面抓取与放置任务 — rsl_rl 2.3+ 兼容向量化环境"""

    # 关节限位 (rad) — 来自 savvy2 URDF
    JOINT_LIMITS_R = np.array([
        [-2.9671, 2.9671], [-2.0944, 2.0944], [-2.9671, 2.9671],
        [-2.4435, 1.5184], [-2.96, 2.96], [-0.83776, 0.83776], [-1.2217, 1.5708],
    ])
    JOINT_LIMITS_L = np.array([
        [-2.9671, 2.9671], [-2.0944, 2.0944], [-2.9671, 2.9671],
        [-2.4435, 1.5184], [-2.96, 2.96], [-0.83776, 0.83776], [-1.5708, 1.2217],
    ])

    # 左臂预备姿态：TCP 悬停在桌面木块工作区上方约 0.2m 处、朝向桌面。
    # 由 IK 数值求解得到（在关节限位内）。TCP 已修正为 link7_L 坐标系 -Y 偏移 0.12m
    # 的真实夹爪抓取点，此 HOME_L 是基于新 TCP 重新标定的（旧值基于错误的 TCP）。
    # 初始 TCP->木块距离约 0.20m，TCP 不压在木块上（不会 reset 就触发抓取）。
    HOME_L = np.array([-1.0562, 0.9709, 0.6496, -2.0730, -1.0573, -0.0842, -1.2842])

    def __init__(self, cfg: EnvCfg, device: str = 'cuda'):
        self.cfg = cfg
        self.device = device
        self.num_envs = cfg.num_envs
        self.num_obs = cfg.obs_dim
        self.num_actions = cfg.act_dim
        self.max_episode_length = int(cfg.episode_length_s * cfg.control_freq)
        self.n_sub = cfg.sim_freq // cfg.control_freq

        xml_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                'assets', 'xml', 'savvy_dual_arm.xml')
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.model.opt.timestep = 1.0 / cfg.sim_freq
        self._init_indices()

        self.datas = [mujoco.MjData(self.model) for _ in range(self.num_envs)]

        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.object_pos = np.zeros((self.num_envs, 3))
        self.goal_pos = np.zeros((self.num_envs, 3))
        self.grasped = np.zeros(self.num_envs, dtype=bool)
        self.placed = np.zeros(self.num_envs, dtype=bool)      # 已放到盘子上（成功）
        self.gripper_open = np.ones(self.num_envs, dtype=bool)
        self.grasp_offset = np.zeros((self.num_envs, 3))
        self.grasp_start_time = np.zeros(self.num_envs, dtype=np.float32)
        self.lifted = np.zeros(self.num_envs, dtype=bool)
        # 上一步"木块到盘子"的距离，用于 potential-based 进度奖励（奖励每步的靠近量）
        self.prev_dist_cube_goal = np.full(self.num_envs, np.nan, dtype=np.float32)
        self.prev_dist_tcp_cube = np.full(self.num_envs, np.nan, dtype=np.float32)
        # 最近完成的 episode 的真实成功率；避免把“成功后停留的步数占比”误当成功率。
        self.recent_episode_successes = deque(maxlen=512)
        # 奖励分解缓存（用于诊断：每项奖励的贡献），键见 _compute_reward
        self.reward_terms = {
            'reach': np.zeros(self.num_envs, dtype=np.float32),   # 阶段1接近木块塑形
            'carry_base': np.zeros(self.num_envs, dtype=np.float32),  # 阶段2抓取基线
            'carry_progress': np.zeros(self.num_envs, dtype=np.float32),  # 搬运进度项
            'carry_shape': np.zeros(self.num_envs, dtype=np.float32),  # 靠近盘子塑形
            'place': np.zeros(self.num_envs, dtype=np.float32),   # 放置成功
            'penalty': np.zeros(self.num_envs, dtype=np.float32), # 正则惩罚合计
        }

        # 磁吸式抓取/放置参数：
        #   SUCTION_THR: TCP 距木块小于此值即“吸附”（提前吸住，避免实体 TCP 撞飞木块）
        #   RELEASE_THR: 被吸木块的水平位置进入盘子半径内即“释放/放置成功”
        #   HOLD_OFFSET_Z: 吸附后木块瞬移到 TCP 正下方该偏移处
        self.SUCTION_THR = 0.06
        self.RELEASE_THR = 0.05     # 盘子半径 5cm（直径 10cm）
        self.HOLD_OFFSET_Z = -0.03
        self.last_actions = np.zeros((self.num_envs, self.num_actions))
        self.rng = np.random.default_rng(cfg.seed)

        self.obs_buf = torch.zeros(self.num_envs, self.num_obs,
                                   device=self.device, dtype=torch.float32)

    def _init_indices(self):
        m = self.model
        self.qpos_r = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f'joint{i}_R')] for i in range(1, 8)])
        self.qpos_l = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f'joint{i}_L')] for i in range(1, 8)])
        self.qvel_r = np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f'joint{i}_R')] for i in range(1, 8)])
        self.qvel_l = np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f'joint{i}_L')] for i in range(1, 8)])
        self.act_r = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f'act_joint{i}_R') for i in range(1, 8)])
        self.act_l = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f'act_joint{i}_L') for i in range(1, 8)])
        self.tcp_r_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'tcp_R')
        self.tcp_l_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'tcp_L')
        self.cube_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'cube')
        self.target_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'target')
        self.cube_free_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'cube_free')
        self.cube_free_qposadr = m.jnt_qposadr[self.cube_free_id]
        self.cube_free_qveladr = m.jnt_dofadr[self.cube_free_id]

        # 从模型动态计算桌面顶面高度与木块半边长，避免在 reset 里写死错误的 z。
        # （之前 reset 把木块放在 z=0.805，而桌面顶面在 0.920，木块会穿过桌面掉到地上）
        table_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'table')
        table_top_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'table_top')
        # 桌面顶面 = table body 世界 z + geom 局部 z 偏移 + geom 半高
        self.table_top_z = float(
            m.body_pos[table_body][2] + m.geom_pos[table_top_gid][2] + m.geom_size[table_top_gid][2]
        )
        cube_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'cube_geom')
        self.cube_half = float(m.geom_size[cube_gid][2])
        # 木块静置在桌面上时的中心高度
        self.cube_rest_z = self.table_top_z + self.cube_half

    def get_observations(self) -> TensorDict:
        return TensorDict({"policy": self.obs_buf}, batch_size=[self.num_envs])

    def reset(self):
        for i in range(self.num_envs):
            self._reset_env(i)
        self._compute_obs()
        return self.get_observations(), {}

    def step(self, actions: torch.Tensor):
        act_np = actions.cpu().numpy()
        act_np = np.clip(act_np, -1.0, 1.0)

        rewards_np = np.zeros(self.num_envs, dtype=np.float32)
        dones_np = np.zeros(self.num_envs, dtype=bool)
        time_outs_np = np.zeros(self.num_envs, dtype=bool)

        for i in range(self.num_envs):
            d = self.datas[i]

            q_r = d.qpos[self.qpos_r]
            q_l = d.qpos[self.qpos_l]
            # 接近阶段保留小动作以保证吸附精度；抓取后加速搬运，确保在 5 秒
            # episode 预算内能从木块区到盘子，而无需放宽成功阈值。
            action_scale = self.cfg.action_scale
            if self.grasped[i]:
                action_scale *= self.cfg.carry_action_scale_multiplier
            tgt_l = np.clip(q_l + act_np[i] * action_scale,
                            self.JOINT_LIMITS_L[:, 0], self.JOINT_LIMITS_L[:, 1])
            d.ctrl[self.act_l] = tgt_l
            d.ctrl[self.act_r] = q_r

            # 在每个 substep 后都检查抓取，而不是只在 control step 末尾检查一次。
            # 这样 TCP 在 substep 中途穿过吸附范围(SUCTION_THR)也能被捕获，
            # 避免因动作过冲"穿过即错过"导致抓取难触发。
            for _ in range(self.n_sub):
                mujoco.mj_step(self.model, d)
                self._update_grasp(i, d)

            rewards_np[i] = self._compute_reward(i, act_np[i])

        self.episode_length_buf += 1

        # episode_length_buf 跟随训练设备（通常是 CUDA），而下方逐环境仿真状态
        # 保存在 NumPy。先显式搬到 CPU，避免 CUDA Tensor 与 NumPy 混合运算。
        timeout_mask = (
            (self.episode_length_buf >= self.max_episode_length)
            .cpu()
            .numpy()
        )
        # 放置是任务终点，不能在成功状态继续累计每步奖励；否则早成功 episode
        # 的 return 可高出数百，造成 value loss 尖峰和随后的策略遗忘。
        success_mask = self.placed.copy()
        # 用于评估日志：reset 前的抓取状态，避免成功后 reset 造成“未抓取”的假象。
        grasped_mask = (self.grasped | self.placed).copy()
        done_mask = timeout_mask | success_mask
        for i in range(self.num_envs):
            if done_mask[i]:
                dones_np[i] = True
                time_outs_np[i] = timeout_mask[i]
                self.recent_episode_successes.append(bool(success_mask[i]))
                self._reset_env(i)

        self.last_actions = act_np.copy()
        self._compute_obs()

        rewards = torch.from_numpy(rewards_np).float().to(self.device)
        dones = torch.from_numpy(dones_np).to(self.device)
        time_outs = torch.from_numpy(time_outs_np).to(self.device)
        successes = torch.from_numpy(success_mask).to(self.device)
        grasps = torch.from_numpy(grasped_mask).to(self.device)

        # 任务诊断指标：rsl_rl 会把 extras['log'] 里的标量在 rollout 上求均值，
        # 写进 TensorBoard（Episode/ 前缀），src/train.py 再导出成 AI 可读的 JSON。
        extras = {
            'time_outs': time_outs,
            'successes': successes,
            'grasped': grasps,
            'log': self._task_metrics(rewards_np),
        }
        return self.get_observations(), rewards, dones, extras

    def _task_metrics(self, rewards_np: np.ndarray) -> dict:
        """汇总当前 step 的任务级诊断指标（跨所有环境求均值）。"""
        dist_cube = np.empty(self.num_envs, dtype=np.float32)
        dist_goal = np.empty(self.num_envs, dtype=np.float32)
        cube_z = np.empty(self.num_envs, dtype=np.float32)
        for i in range(self.num_envs):
            d = self.datas[i]
            tcp_l = d.xpos[self.tcp_l_id]
            cube_pos = d.xpos[self.cube_body_id]
            dist_cube[i] = np.linalg.norm(cube_pos - tcp_l)
            dist_goal[i] = np.linalg.norm(cube_pos - self.goal_pos[i])
            cube_z[i] = cube_pos[2]
        # grasp_rate: 当前被吸附或已放置(说明吸附过) 的比例
        grasped_f = (self.grasped | self.placed).astype(np.float32)
        # 成功率使用已结束 episode 的滚动均值。成功 episode 会立即 reset，不能再
        # 用当前 placed 状态的时间占比作为“成功率”。
        success_rate = (
            float(np.mean(self.recent_episode_successes))
            if self.recent_episode_successes else 0.0
        )
        dropped_f = (cube_z < self.table_top_z - 0.05).astype(np.float32)

        # 阶段占比：当前处于各阶段的环境比例（判断"卡在哪个阶段"）
        stage_reach = (~self.grasped & ~self.placed)   # 还没抓到
        stage_carry = (self.grasped & ~self.placed)    # 抓到了、在搬运
        # 抓取后木块到盘子的平均距离（只统计正在搬运的环境，反映搬运进展）
        carry_dist = float(dist_goal[stage_carry].mean()) if stage_carry.any() else 0.0

        metrics = {
            'task/dist_tcp_to_cube': float(dist_cube.mean()),
            'task/dist_cube_to_goal': float(dist_goal.mean()),
            'task/dist_cube_to_goal_grasped': carry_dist,   # 仅搬运中：更能反映搬运是否推进
            'task/grasp_rate': float(grasped_f.mean()),
            'task/success_rate': success_rate,
            'task/cube_dropped_rate': float(dropped_f.mean()),
            'task/cube_z_mean': float(cube_z.mean()),
            'task/step_reward_mean': float(rewards_np.mean()),
            # 阶段占比
            'stage/reach_frac': float(stage_reach.mean()),
            'stage/carry_frac': float(stage_carry.mean()),
            'stage/placed_frac': float(self.placed.mean()),
        }
        # 奖励分解：各项对总 reward 的平均贡献（排查是哪项主导/拖累）
        for k, v in self.reward_terms.items():
            metrics[f'reward/{k}'] = float(v.mean())
        return metrics

    def _reset_env(self, i: int):
        mujoco.mj_resetData(self.model, self.datas[i])
        # 左臂重置到预备姿态（TCP 悬停在桌面工作区上方），缩短初始逼近距离。
        # 加一点小随机扰动，避免每个 episode 完全相同、增加姿态多样性。
        q_home = self.HOME_L + self.rng.uniform(
            -self.cfg.home_joint_jitter, self.cfg.home_joint_jitter, size=7
        )
        q_home = np.clip(q_home, self.JOINT_LIMITS_L[:, 0], self.JOINT_LIMITS_L[:, 1])
        self.datas[i].qpos[self.qpos_l] = q_home
        mujoco.mj_forward(self.model, self.datas[i])

        cube_init = np.array([
            self.cfg.cube_center_x + self.rng.uniform(-self.cfg.cube_xy_jitter, self.cfg.cube_xy_jitter),
            self.cfg.cube_center_y + self.rng.uniform(-self.cfg.cube_xy_jitter, self.cfg.cube_xy_jitter),
            self.cube_rest_z,   # 静置在桌面上（之前写死 0.805 会穿桌面掉落）
        ], dtype=np.float32)
        self.datas[i].qpos[self.cube_free_qposadr:self.cube_free_qposadr + 7] = np.array([
            cube_init[0], cube_init[1], cube_init[2], 1.0, 0.0, 0.0, 0.0,
        ], dtype=np.float32)
        self.datas[i].qvel[self.cube_free_qveladr:self.cube_free_qveladr + 6] = 0.0

        self.object_pos[i] = cube_init
        # 目标中心 (0.45,0.38)：离木块区(0.30,0.35)较近，缩短"抓取→搬运"跨度，
        # 保证在 episode 步数预算内能完成搬运；±10cm 全范围在工作空间可达。
        self.goal_pos[i] = np.array([
            self.cfg.goal_center_x + self.rng.uniform(-self.cfg.goal_xy_jitter, self.cfg.goal_xy_jitter),
            self.cfg.goal_center_y + self.rng.uniform(-self.cfg.goal_xy_jitter, self.cfg.goal_xy_jitter),
            self.cube_rest_z,   # 目标点与木块中心等高（同为 cube_rest_z）
        ], dtype=np.float32)
        # 把可视化用的绿色小球(target body)对齐到目标点，使其中心与木块中心同高。
        # target 是静态 body（无 freejoint），位置由 model.body_pos 决定；
        # 多环境共用同一 model，可视化只用 env0，故按当前环境的 goal_pos 更新。
        self.model.body_pos[self.target_body_id] = self.goal_pos[i]
        self.grasped[i] = False
        self.placed[i] = False
        self.gripper_open[i] = True
        self.grasp_offset[i] = 0.0
        self.grasp_start_time[i] = 0.0
        self.lifted[i] = False
        self.prev_dist_cube_goal[i] = np.nan   # 新 episode 清空进度基准
        self.prev_dist_tcp_cube[i] = np.nan
        self.episode_length_buf[i] = 0
        self.last_actions[i] = 0.0
        mujoco.mj_forward(self.model, self.datas[i])

    def _compute_obs(self):
        obs_np = np.zeros((self.num_envs, self.num_obs), dtype=np.float32)
        for i in range(self.num_envs):
            d = self.datas[i]
            tcp_l = d.xpos[self.tcp_l_id]
            self._update_grasp(i, d)
            cube_pos = d.xpos[self.cube_body_id]
            self.object_pos[i] = cube_pos
            # grasped 标志位：让策略明确区分“接近木块”与“搬运到盘子”两个阶段，
            # 否则吸附前后 obs 相似、策略无法学出两套不同行为。
            grasped_flag = 1.0 if self.grasped[i] else 0.0
            obs_np[i] = np.concatenate([
                d.qpos[self.qpos_l],           # 7
                d.qvel[self.qvel_l],           # 7
                cube_pos - tcp_l,              # 3 木块相对手
                self.goal_pos[i] - cube_pos,   # 3 盘子相对木块
                self.goal_pos[i] - tcp_l,      # 3 盘子相对手（搬运阶段的直接目标信号）
                self.last_actions[i],          # 7
                [grasped_flag],                # 1 是否已吸附
            ])
        self.obs_buf.copy_(torch.from_numpy(obs_np).to(self.device))

    def _update_grasp(self, i: int, d):
        """磁吸式抓取与放置：
        - 未吸附时：TCP 距木块 < SUCTION_THR 即“吸附”（提前吸住，不靠实体接触，
          避免 TCP 把自由木块撞飞）。吸附后木块瞬移到 TCP 正下方跟随。
        - 已吸附时：木块中心水平位置进入盘子半径(RELEASE_THR)内即“释放”，
          木块落到盘子中心、标记放置成功，之后不再跟随。
        """
        if self.placed[i]:
            return  # 已成功放置，木块留在盘子上不再动

        tcp_l = d.xpos[self.tcp_l_id]
        cube_pos = d.xpos[self.cube_body_id]

        if not self.grasped[i]:
            dist = np.linalg.norm(cube_pos - tcp_l)
            if dist < self.SUCTION_THR and cube_pos[2] < self.table_top_z + 0.10:
                self.grasped[i] = True
                self.gripper_open[i] = False
                self.grasp_start_time[i] = self.episode_length_buf[i]

        if self.grasped[i]:
            # 木块瞬移到 TCP 正下方（磁吸对齐）
            hold_pos = tcp_l.copy()
            hold_pos[2] = tcp_l[2] + self.HOLD_OFFSET_Z
            hold_pos[2] = max(hold_pos[2], self.cube_rest_z - 0.03)  # 不低于桌面下沿
            self.lifted[i] = hold_pos[2] > self.cube_rest_z + 0.01

            # 检查是否到达盘子上方（水平距离进入盘子半径）→ 释放放置
            goal = self.goal_pos[i]
            horiz = np.linalg.norm(hold_pos[:2] - goal[:2])
            if horiz < self.RELEASE_THR:
                # 释放：木块落到盘子中心、静置在盘面上
                place_pos = np.array([goal[0], goal[1], self.cube_rest_z], dtype=np.float32)
                d.qpos[self.cube_free_qposadr:self.cube_free_qposadr + 7] = np.concatenate(
                    [place_pos, [1.0, 0.0, 0.0, 0.0]])
                d.qvel[self.cube_free_qveladr:self.cube_free_qveladr + 6] = 0.0
                self.placed[i] = True
                self.grasped[i] = False
                mujoco.mj_forward(self.model, d)
                return

            quat = d.qpos[self.cube_free_qposadr + 3:self.cube_free_qposadr + 7].copy()
            d.qpos[self.cube_free_qposadr:self.cube_free_qposadr + 7] = np.concatenate([hold_pos, quat])
            d.qvel[self.cube_free_qveladr:self.cube_free_qveladr + 6] = 0.0
            mujoco.mj_forward(self.model, d)

    def _compute_reward(self, i: int, action: np.ndarray) -> float:
        d = self.datas[i]
        tcp_l = d.xpos[self.tcp_l_id]
        cube_pos = d.xpos[self.cube_body_id]
        goal = self.goal_pos[i]
        dist_to_cube = np.linalg.norm(cube_pos - tcp_l)
        # 放置成功只由水平距离决定；dense reward 必须使用同一个量，不能把抓取
        # 后正常的上下浮动误判成“远离盘子”。
        dist_cube_goal = np.linalg.norm(cube_pos[:2] - goal[:2])

        # ===== 严格递增的势能阶梯 =====
        # 核心修复：之前"抓取后基线(1.0)比不抓贴着木块的塑形峰值(1.5)还低"，
        # 导致抓取是【亏本】的，策略学会"贴着木块刷分不抓"→ grasp_rate 持续退化。
        # 现在给每个阶段一个明确递增的基线，保证：
        #   接近木块(0~2) < 抓取(基线4起) < 搬到盘子(基线4+塑形到7) < 放置成功(12)
        # 任何前进一步总回报都严格更高，绝不倒退，杜绝"摆烂刷分"。

        # 关键：不能给“处于某阶段”持续的大正奖励，否则策略会学会拖延（例如
        # 拿住木块后慢慢移动）。以下奖励以距离的减少量为主，配合小时间成本，
        # 因而更快完成任务的累计回报严格更高。

        # 每步先清零该 env 的奖励分解缓存（用于诊断）
        for k in self.reward_terms:
            self.reward_terms[k][i] = 0.0

        # ---- 阶段3：已放置成功（终端奖励）----
        if self.placed[i]:
            self.prev_dist_cube_goal[i] = np.nan
            self.prev_dist_tcp_cube[i] = np.nan
            self.reward_terms['place'][i] = self.cfg.success_reward
            return self.cfg.success_reward

        if not self.grasped[i]:
            # ---- 阶段1：只奖励“比上一步更接近木块”----
            progress = 0.0 if np.isnan(self.prev_dist_tcp_cube[i]) else np.clip(
                self.prev_dist_tcp_cube[i] - dist_to_cube, -0.03, 0.03
            )
            reach = 10.0 * progress + 0.05 * np.exp(-dist_to_cube**2 / 0.08**2)
            self.reward_terms['reach'][i] = reach
            r = reach
            self.prev_dist_cube_goal[i] = np.nan
            self.prev_dist_tcp_cube[i] = dist_to_cube
        else:
            # ---- 阶段2：首次抓取给一次性奖励，之后只奖励向盘子推进----
            first_grasp_step = np.isnan(self.prev_dist_cube_goal[i])
            grasp_bonus = 1.0 if first_grasp_step else 0.0
            self.reward_terms['carry_base'][i] = grasp_bonus
            r = grasp_bonus
            if not first_grasp_step:
                progress = np.clip(self.prev_dist_cube_goal[i] - dist_cube_goal, -0.04, 0.04)
                self.reward_terms['carry_progress'][i] = 12.5 * progress
                r += 12.5 * progress
            self.prev_dist_cube_goal[i] = dist_cube_goal
            self.prev_dist_tcp_cube[i] = np.nan
            # 不提供按时间累计的近目标 shaping：在约 8 cm 处每步给正奖励会让
            # 策略停在盘子旁刷分，而不进入 RELEASE_THR 成功半径。progress 是唯一的
            # 稠密搬运信号，终端成功奖励负责明确区分“靠近”与“完成放置”。
            self.reward_terms['carry_shape'][i] = 0.0

        # ---- 正则惩罚（保持为辅助项，不能盖过任务奖励）----
        penalty = -0.005 * np.sum(action**2)
        penalty += -0.002 * np.sum((action - self.last_actions[i])**2)
        penalty += self.cfg.time_penalty
        # 上轮末期此项约 -0.316/step，而 reach 仅 -0.072/step，已反客为主，
        # 使策略学会远离限位而非接近木块。限位仍受动作 clip 和 MuJoCo 约束，
        # 故只保留一个很小的软偏好（即使七个关节都在边界区，总量也约 -0.035）。
        penalty += self.cfg.limit_penalty_coef * self._limit_penalty(
            d.qpos[self.qpos_l], self.JOINT_LIMITS_L
        )
        self.reward_terms['penalty'][i] = penalty
        r += penalty
        return float(r)

    def _limit_penalty(self, q: np.ndarray, limits: np.ndarray) -> float:
        # 仅在最后 5% 的关节行程内给软惩罚；HOME_L 本身位于安全区。
        margin = 0.05
        pen = 0.0
        for i in range(7):
            lo, hi = limits[i]
            rng = hi - lo
            if q[i] < lo + margin * rng:
                pen -= ((lo + margin * rng - q[i]) / (margin * rng))**2
            elif q[i] > hi - margin * rng:
                pen -= ((q[i] - hi + margin * rng) / (margin * rng))**2
        return pen
