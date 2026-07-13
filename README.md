# ARM_RL

## 一、项目简介

本项目用于训练 Savvy 机械臂左臂完成桌面木块抓取与放置任务，右臂保持锁定。项目使用 MuJoCo 仿真环境和 `rsl_rl` 的 PPO 训练器进行强化学习训练，策略观测为 31 维、动作为 7 维。目前已实现 YAML 驱动的 RL 训练、Checkpoint 保存、统一评估、TensorBoard 查看和独立训练报告生成，模型与训练日志保存在 `runs/`，训练报告保存在对应的 `runs/` 目录。历史 Stage 1B 固定任务中，`model_1000.pt` 的 5 回合无渲染复核为 5/5 成功；更大随机范围下的泛化能力和长期训练稳定性仍在验证。

## 二、项目结构

```text
ARM_RL/
├── README.md
├── pyproject.toml
├── uv.lock
├── scripts/                         # 项目正式启动脚本
│   ├── train_rl.sh
│   ├── eval.sh
│   ├── tensorboard.sh
│   └── training_report.sh
├── configs/                         # 与正式脚本对应的 YAML 配置
│   ├── train_rl.yaml
│   ├── eval.yaml
│   ├── tensorboard.yaml
│   └── training_report.yaml
├── src/                             # 训练、评估和训练报告代码
├── env/                             # 环境、任务、奖励和 MuJoCo 资源
├── runs/                            # Checkpoint、TensorBoard 日志和历史训练指标
├── eval/                            # 评估视频输出目录
├── docs/                            # 项目补充文档
├── sim2real/                        # 模型导出和部署相关内容
│   ├── README.md
│   ├── scripts/
│   │   └── export_onnx.sh
│   ├── configs/
│   │   └── export_onnx.yaml
│   ├── export/
│   └── interfaces/
├── test/                            # 端到端功能测试及测试结果
└── tests/                           # 任务基础测试
```

- `scripts/`：项目正式启动脚本。
- `configs/`：与启动脚本对应的 YAML 配置。
- `src/`：训练入口、评估和训练报告工具代码。
- `env/`：环境、任务、奖励、观测、动作和仿真资源。
- `runs/`：训练模型、TensorBoard 数据和保留的历史训练指标。
- `eval/`：保存评估产生的 MP4 视频。
- `sim2real/`：模型导出、部署推理和真机迁移相关内容。
- `test/`：端到端功能测试、测试配置和隔离测试结果。

## 三、环境安装

每个项目都在自己的根目录下使用独立 `.venv`，不得在三个项目之间复用环境。

### 1. 进入项目

```bash
cd /home/hirobot/ARM_RL
```

### 2. 安装 uv

系统已经安装 `uv` 时跳过此步。

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc
uv --version
```

### 3. 创建独立环境

项目要求 Python 3.10。

```bash
uv venv .venv --python 3.10
source .venv/bin/activate
which python
python --version
```

`which python` 应指向：

```text
/home/hirobot/ARM_RL/.venv/bin/python
```

### 4. 安装依赖

项目使用 `pyproject.toml` 和 `uv.lock` 管理依赖。

```bash
uv sync
```

MuJoCo 由项目依赖安装。正式训练配置默认使用 `device: cuda`，因此运行 GPU 训练还需要系统已正确安装 NVIDIA 驱动和可用 CUDA；没有 CUDA 时，在 `configs/train_rl.yaml` 中将 `device` 改为 `cpu`。

### 5. 后续进入项目

```bash
cd /home/hirobot/ARM_RL
source .venv/bin/activate
```

退出环境：

```bash
deactivate
```

## 四、项目运行

以下命令默认在项目根目录执行，并且已经激活 `.venv`。

### 1. RL 训练

```bash
bash scripts/train_rl.sh
```

用途：执行左臂桌面抓取与放置的强化学习训练。  
配置：`configs/train_rl.yaml`。  
输出：`runs/<实验名>/<时间戳>/`，其中包含 `model_*.pt` 和 TensorBoard 事件文件。  
参数修改：在 `configs/train_rl.yaml` 中修改环境数量、任务参数、训练轮数、PPO 参数和保存间隔。

### 2. 模型验证

```bash
bash scripts/eval.sh
```

用途：加载指定 Checkpoint，执行确定性策略评估；`render: true` 时打开 MuJoCo viewer。  
配置：`configs/eval.yaml`。  
输入：在 `configs/eval.yaml` 的 `paths.policy_checkpoint` 中填写需要验证的 Checkpoint 相对路径。  
输出：终端中的逐回合奖励、抓取状态和成功率，以及 `eval/<实验名>/<评估时间>/videos/episode_001.mp4` 至 `episode_005.mp4`。  
参数修改：在 `configs/eval.yaml` 中修改 Checkpoint 路径、评估回合数、渲染开关、视频分辨率、帧率、输出根目录、设备和任务参数。

所有兼容的 RL Checkpoint 共用 `eval.sh`；验证不同模型时，只修改 `configs/eval.yaml` 中的 `paths.policy_checkpoint`。

### 3. 查看 TensorBoard

```bash
bash scripts/tensorboard.sh
```

用途：读取训练日志并启动 TensorBoard，自动选择 YAML 端口范围内第一个未被监听的端口。  
配置：`configs/tensorboard.yaml`。  
输入：`logdir` 指定的 TensorBoard 日志目录，默认是 `runs/`。  
输出：终端打印实际访问地址；TensorBoard 不生成新的训练文件。  
参数修改：在 `configs/tensorboard.yaml` 中修改 `paths.log_dir`、`logging.host`、`logging.port_start` 和 `logging.port_end`。

默认地址从 `http://127.0.0.1:6006` 开始自动选择；若 6006 已被占用，脚本会继续搜索至 `port_end`。远程服务器使用时，本地终端执行：

```bash
ssh -L 6006:localhost:6006 用户名@服务器地址
```

然后根据脚本终端打印的实际端口调整本地转发端口。

### 4. 生成训练报告

```bash
bash scripts/training_report.sh
```

用途：只读取已有 run 中的 TensorBoard 事件文件，生成独立训练报告。  
配置：`configs/training_report.yaml`。  
输入：`runs_root` 下的 `run_dir`，或 `mode: all` 时全部包含 TensorBoard 事件文件的 run。  
输出：所选 `run_dir` 内的 `training_report.json`、`training_report.csv` 和 `training_report.md`。  
参数修改：在 `configs/training_report.yaml` 中修改 `report.mode`、`paths.run_dir`、`paths.runs_root` 和 `report.metadata`。

该脚本不继续训练、不修改 Checkpoint 或 TensorBoard 文件；会更新所选 run 内同名的训练报告文件。

### 5. 运行项目测试

```bash
bash test/run_all.sh
```

用途：检查导入、路径、配置、1 轮 RL smoke training、Checkpoint、评估、TensorBoard、训练报告和 ONNX 导出。  
配置：`test/configs/`。  
输出：`test/results/`。  
参数修改：在 `test/configs/` 中修改隔离测试配置。

测试结果不会写入正式的 `runs/` 或 `eval/`。

### 6. 全部终端命令汇总

```bash
# 进入项目并激活环境
cd /home/hirobot/ARM_RL
source .venv/bin/activate

# RL 训练
bash scripts/train_rl.sh

# 模型验证；切换模型时修改 configs/eval.yaml
bash scripts/eval.sh

# 查看 TensorBoard；端口范围在 configs/tensorboard.yaml 中设置
bash scripts/tensorboard.sh

# 生成训练报告；切换 run 时修改 configs/training_report.yaml
bash scripts/training_report.sh

# 运行端到端测试
bash test/run_all.sh
```

## 五、sim2real

当前项目的 sim2real 部分尚未正式完成。现阶段的训练、验证、TensorBoard 和训练报告生成均不依赖该目录；后续所有模型导出、部署推理、真机接口、标定和安全限制相关内容都将在 `sim2real/` 中实现。

当前已提供 ONNX 导出脚本：

```bash
bash sim2real/scripts/export_onnx.sh
```

用途：将 `sim2real/configs/export_onnx.yaml` 中 `paths.policy_checkpoint` 指定的策略导出为 ONNX。  
配置：`sim2real/configs/export_onnx.yaml`。  
输入：`paths.policy_checkpoint` 指向的训练 Checkpoint。  
输出：`onnx.output_path` 指定的文件，默认是 `sim2real/outputs/onnx/policy.onnx`。  
参数修改：在 `sim2real/configs/export_onnx.yaml` 中修改 Checkpoint 路径和 ONNX 输出路径。

当前仅验证了 ONNX 文件结构及其与 PyTorch actor 的输出一致性。`sim2real/interfaces/deploy_legacy/ros2_inference.py` 是未适配当前 31 维观测、7 维动作策略的旧 ROS2 接口；当前没有部署推理、机器人控制、标定、安全限制、传感器接入或真机验证能力，不能用于硬件。
