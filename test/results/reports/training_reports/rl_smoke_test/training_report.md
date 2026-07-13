# 训练运行总结

- 日志目录: `/home/hirobot/ARM_RL/test/results/runs/rl_smoke_test`
- 标量数量: 29

## 自动诊断

- episode 长度始终顶格 (~29)，没有提前成功结束——任务可能从未达成（够不到/抓不到）。
- 成功率末值 0.000，最高 0.000。
- 抓取率末值 0.000，最高 0.000。
- 阶段占比末值：搬运中 0.00 / 已放置 0.000。
- 奖励分解(末值均值): reach=0.006, carry_base=0.000, carry_progress=0.000, carry_shape=0.000, place=0.000, penalty=-0.005

## 关键指标（首值 → 末值 | 最优）

| 指标 | 首值 | 末值 | 最小 | 最大 | 趋势 |
|------|------|------|------|------|------|
| Train/mean_reward | -0.0127 | -0.0127 | -0.0127 | -0.0127 | flat |
| Train/mean_episode_length | 28.7500 | 28.7500 | 28.7500 | 28.7500 | flat |
| Loss/learning_rate | 0.0000 | 0.0000 | 0.0000 | 0.0000 | flat |
| Policy/mean_std | 0.1999 | 0.1999 | 0.1999 | 0.1999 | flat |
| task/success_rate | 0.0000 | 0.0000 | 0.0000 | 0.0000 | flat |
| task/grasp_rate | 0.0000 | 0.0000 | 0.0000 | 0.0000 | flat |
| task/dist_tcp_to_cube | 0.5729 | 0.5729 | 0.5729 | 0.5729 | flat |
| task/dist_cube_to_goal | 0.9917 | 0.9917 | 0.9917 | 0.9917 | flat |
| task/cube_dropped_rate | 0.0000 | 0.0000 | 0.0000 | 0.0000 | flat |
