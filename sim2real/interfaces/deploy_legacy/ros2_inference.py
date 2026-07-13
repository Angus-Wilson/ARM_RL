#!/usr/bin/env python3
"""
ROS2 推理脚本 — 部署到真机（Jetson Thor 运行）

⚠️ 注意：本脚本仍是**旧的双臂到达任务**逻辑（观测 58 维、动作 14 维、
双臂 target_r/target_l）。与当前训练环境（左臂桌面抓取，观测 31 维、动作 7 维）
**不匹配**。若要部署当前 grasp 策略，需要重写本脚本：
  - obs 改为 31 维（见 env/tasks/savvy_vec_env.py 的 _compute_obs）
  - action 改为 7 维，只发左臂关节 target
  - 需要从感知获取木块位姿和目标点
在完成重写前，请勿直接用于真机。

用法（旧双臂逻辑，仅供参考）：
  # 先在 arm workspace 启动 dual_arm_node
  ros2 launch tianji_bringup dual_arm.launch.py

  # 切换模式
  ros2 topic pub --once /tianji/arm_a/set_mode std_msgs/msg/String "{data: 'joint_pos 20 20'}"
  ros2 topic pub --once /tianji/arm_b/set_mode std_msgs/msg/String "{data: 'joint_pos 20 20'}"

  # 运行推理
  python sim2real/interfaces/deploy_legacy/ros2_inference.py --model policy.onnx --target_r 0.3 0.0 1.2 --target_l -0.3 0.0 1.2

依赖: pip install rclpy onnxruntime-gpu numpy
"""

import argparse
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True, help='ONNX 模型路径')
    parser.add_argument('--action_scale', type=float, default=0.05)
    parser.add_argument('--freq', type=float, default=50.0)
    parser.add_argument('--target_r', nargs=3, type=float, default=[0.3, 0.0, 1.2])
    parser.add_argument('--target_l', nargs=3, type=float, default=[-0.3, 0.0, 1.2])
    args = parser.parse_args()

    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Float64MultiArray
    import onnxruntime as ort

    rclpy.init()

    class InferenceNode(Node):
        def __init__(self):
            super().__init__('savvy_rl_inference')
            self.session = ort.InferenceSession(args.model,
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
            self.input_name = self.session.get_inputs()[0].name

            self.q_r = np.zeros(7)
            self.q_l = np.zeros(7)
            self.dq_r = np.zeros(7)
            self.dq_l = np.zeros(7)
            self.tcp_r = np.zeros(3)
            self.tcp_l = np.zeros(3)
            self.last_action = np.zeros(14)
            self.target_r = np.array(args.target_r)
            self.target_l = np.array(args.target_l)
            self.prev_q_r = np.zeros(7)
            self.prev_q_l = np.zeros(7)
            self.ready = False

            self.sub_jr = self.create_subscription(Float64MultiArray, '/tianji/arm_b/fb_joints', self._cb_jr, 10)
            self.sub_jl = self.create_subscription(Float64MultiArray, '/tianji/arm_a/fb_joints', self._cb_jl, 10)
            self.sub_cr = self.create_subscription(Float64MultiArray, '/tianji/arm_b/cart_fb', self._cb_cr, 10)
            self.sub_cl = self.create_subscription(Float64MultiArray, '/tianji/arm_a/cart_fb', self._cb_cl, 10)
            self.pub_r = self.create_publisher(Float64MultiArray, '/tianji/arm_b/joint_target', 10)
            self.pub_l = self.create_publisher(Float64MultiArray, '/tianji/arm_a/joint_target', 10)
            self.timer = self.create_timer(1.0 / args.freq, self._loop)
            self.get_logger().info(f'RL 推理启动: {args.model}')

        def _cb_jr(self, msg):
            if len(msg.data) >= 7:
                self.prev_q_r = self.q_r.copy()
                self.q_r = np.deg2rad(msg.data[:7])
                self.dq_r = (self.q_r - self.prev_q_r) * args.freq
                self.ready = True

        def _cb_jl(self, msg):
            if len(msg.data) >= 7:
                self.prev_q_l = self.q_l.copy()
                self.q_l = np.deg2rad(msg.data[:7])
                self.dq_l = (self.q_l - self.prev_q_l) * args.freq

        def _cb_cr(self, msg):
            if len(msg.data) >= 3:
                self.tcp_r = np.array(msg.data[:3]) * 0.001

        def _cb_cl(self, msg):
            if len(msg.data) >= 3:
                self.tcp_l = np.array(msg.data[:3]) * 0.001

        def _loop(self):
            if not self.ready:
                return
            obs = np.concatenate([
                self.q_r, self.dq_r, self.target_r - self.tcp_r, np.zeros(3), self.last_action[:7],
                self.q_l, self.dq_l, self.target_l - self.tcp_l, np.zeros(3), self.last_action[7:],
                self.tcp_r - self.tcp_l, [np.linalg.norm(self.tcp_r - self.tcp_l)],
            ]).astype(np.float32).reshape(1, -1)

            action = self.session.run(None, {self.input_name: obs})[0].flatten()
            action = np.clip(action, -1.0, 1.0)
            self.last_action = action

            tgt_r = np.rad2deg(self.q_r + action[:7] * args.action_scale)
            tgt_l = np.rad2deg(self.q_l + action[7:] * args.action_scale)

            msg_r = Float64MultiArray(data=tgt_r.tolist())
            msg_l = Float64MultiArray(data=tgt_l.tolist())
            self.pub_r.publish(msg_r)
            self.pub_l.publish(msg_l)

    node = InferenceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
