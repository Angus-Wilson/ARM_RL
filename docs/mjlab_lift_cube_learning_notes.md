# mjlab 机械臂抓取木块任务学习笔记

本文档基于当前 `mjlab` 源码整理，目标是把“这个项目怎么训练机械臂抓取/抬升木块”和“如何替换成自己的机械臂”讲成一份可执行的改造手册。重点包括 reward 设计、环境配置、MJCF/XML 机械臂配置、训练入口，以及新机械臂接入时要改的代码。

## 开始搭建前：你需要给我什么

如果你希望我直接开始帮你把自己的机械臂接进这个项目，最好把下面资料放到一个目录里，或告诉我它们的路径。资料越完整，我能越快从“能加载模型”推进到“能打开仿真、注册任务、跑 PPO smoke test”。

### A. 必需文件

| 资料 | 用途 | 备注 |
|---|---|---|
| 机械臂 `URDF` 或已转换好的 MuJoCo `MJCF/XML` | 生成/加载机器人模型 | 当前项目实际加载的是 MuJoCo `MjSpec` / MJCF XML；如果只有 URDF，需要先转换和清理 |
| mesh 文件夹 | 让视觉模型和碰撞模型能正常加载 | 常见格式是 `.stl`、`.dae`、`.obj`；路径要和 URDF/MJCF 对得上 |
| 关节名称、关节限位、默认站姿/初始姿态 | 配置 `HOME_KEYFRAME`、action、reward 限位 | 最好说明哪些关节需要控制，哪些是 mimic/passive |
| 夹爪说明 | 配置抓取动作、指尖碰撞、mimic/equality | 包括左右指关节名、开合范围、是否一个电机驱动两个手指 |
| 末端执行器中心点说明 | 配置 `grasp_site` | 可以给一个 link 名和相对位姿；没有的话我会先按夹爪中心估一个 site |
| actuator/电机参数 | 配置 stiffness、damping、effort limit、action scale | 如果暂时没有真实参数，可以先用保守仿真参数启动 |

### B. 强烈建议提供

| 资料 | 用途 |
|---|---|
| 机器人工作空间和桌面/地面坐标说明 | 设置木块起点、目标点范围、机器人 base 位姿 |
| 木块尺寸、质量、摩擦要求 | 设置 `get_cube_spec()` 和接触参数 |
| 任务目标描述 | 区分“抬高”“移动到空中点”“放到桌面指定点”“释放后稳定” |
| 相机参数和安装位姿 | 如果要训练 RGB/Depth 视觉策略，需要配置 camera sensor |
| 真实机器人控制接口说明 | 后续导出 ONNX、部署策略、动作缩放时会用到 |
| 一段你希望复现的操作视频或示意图 | 帮助判断末端 site、目标区域和奖励阶段 |

### C. 我拿到资料后可以直接做什么

1. 把 URDF/MJCF 整理到 `asset_zoo/robots/<your_arm>/xmls/`。
2. 补齐 mesh 资源加载、`get_spec()`、`get_<your_arm>_robot_cfg()`。
3. 配置初始姿态、关节 actuator、action scale 和碰撞参数。
4. 在 XML 里添加或校准 `grasp_site`、指尖 collision geom、相机。
5. 新建 `tasks/manipulation/config/<your_arm>/`，复用 lift cube 任务并替换机器人适配层。
6. 注册新任务，例如 `Mjlab-Lift-Cube-YourArm`。
7. 导出完整场景 XML，检查 MuJoCo compile、mesh、关节、碰撞。
8. 用 zero/random policy 打开 viewer 验证场景。
9. 跑小规模 PPO smoke test，再给出下一步 reward 和参数调优建议。

### D. 最小可开工包

如果你现在只想先跑起来，最低限度给我这些就可以：

```text
your_robot.urdf 或 your_robot.xml
meshes/
关节控制列表
夹爪开合关节说明
默认初始姿态
希望木块从哪里抓、放到哪里
```

有了这些，我就可以先搭一个能加载、能随机动作、能注册训练任务的版本；真实电机参数、相机、精细 reward 可以后续迭代。

## 1. 项目中与抓取木块最相关的文件

当前抓取木块任务位于：

| 作用 | 文件 |
|---|---|
| 通用抓取/抬升任务配置 | `tasks/manipulation/lift_cube_env_cfg.py` |
| YAM 机械臂任务适配 | `tasks/manipulation/config/yam/env_cfgs.py` |
| YAM PPO 训练超参数 | `tasks/manipulation/config/yam/rl_cfg.py` |
| 任务注册 | `tasks/manipulation/config/yam/__init__.py` |
| manipulation 奖励函数 | `tasks/manipulation/mdp/rewards.py` |
| manipulation 观测函数 | `tasks/manipulation/mdp/observations.py` |
| 目标点和木块重置命令 | `tasks/manipulation/mdp/commands.py` |
| 终止条件 | `tasks/manipulation/mdp/terminations.py` |
| YAM 机械臂常量和 actuator 配置 | `asset_zoo/robots/i2rt_yam/yam_constants.py` |
| YAM MuJoCo XML | `asset_zoo/robots/i2rt_yam/xmls/yam.xml` |
| 训练入口 | `scripts/train.py` |
| 播放/可视化入口 | `scripts/play.py` |
| 导出完整场景 XML | `scripts/export_scene.py` |
| 环境注册表 | `tasks/registry.py` |

可以先运行：

```bash
python -m mjlab.scripts.list_envs manipulation
```

当前 YAM 相关任务名：

```text
Mjlab-Lift-Cube-Yam
Mjlab-Lift-Cube-Yam-Rgb
Mjlab-Lift-Cube-Yam-Depth
```

## 2. 仿真环境是什么

这个项目不是 Gymnasium 里简单单环境仿真，而是一个 manager-based RL 环境：

- 物理引擎：MuJoCo。
- GPU 并行仿真：`mujoco_warp` / Warp。
- RL 框架：RSL-RL 的 PPO on-policy runner。
- 环境抽象：`ManagerBasedRlEnv`。
- 场景组合：`Scene` 把 terrain、robot、cube、sensor 通过 `MjSpec.attach()` 拼成一个 MuJoCo model。
- 默认 manipulation 地形：平面 `TerrainEntityCfg(terrain_type="plane")`。

关键配置在 `make_lift_cube_env_cfg()`：

```python
sim=SimulationCfg(
  nconmax=55,
  njmax=600,
  mujoco=MujocoCfg(
    timestep=0.005,
    iterations=10,
    ls_iterations=20,
    impratio=10,
    cone="elliptic",
  ),
),
decimation=4,
episode_length_s=20.0,
```

因此：

- MuJoCo 物理步长是 `0.005 s`。
- 一个 RL step 执行 `4` 个物理步。
- 控制频率约为 `1 / (0.005 * 4) = 50 Hz`。
- 每个 episode 时长 `20 s`，约 `1000` 个 RL step。

`scene.num_envs` 在基础配置里是 `1`，训练时通常通过命令行覆盖，例如：

```bash
python -m mjlab.scripts.train Mjlab-Lift-Cube-Yam --env.scene.num-envs 1024
```

## 3. 环境是怎么配置出来的

### 3.1 通用任务配置

`tasks/manipulation/lift_cube_env_cfg.py` 定义了一个“与具体机械臂弱耦合”的基础抓取任务：

- observation：关节位置、关节速度、末端到木块向量、木块到目标向量、上一帧动作。
- action：关节位置控制 `JointPositionActionCfg`。
- command：采样木块初始位姿和目标点。
- event：reset、关节重置、指尖摩擦随机化。
- reward：接近木块、把木块带到目标点、动作平滑、关节限位、关节速度惩罚。
- termination：超时、末端非法碰地。
- curriculum：训练步数增长后提高关节速度惩罚权重。

注意里面很多字段留给具体机器人填：

```python
SceneEntityCfg("robot", site_names=())      # 末端 site，YAM 填 grasp_site
sensor.primary.pattern = ""                 # 末端碰撞 body，YAM 填 link_6
cfg.viewer.body_name = ""                   # viewer 跟随 body，YAM 填 arm
fingertip geom_names=()                     # 指尖碰撞 geom 正则
```

### 3.2 YAM 机械臂适配层

`tasks/manipulation/config/yam/env_cfgs.py` 把通用任务和 YAM 机械臂拼起来：

```python
cfg.scene.entities = {
  "robot": get_yam_robot_cfg(),
  "cube": EntityCfg(spec_fn=get_cube_spec),
}
```

木块是代码生成的 MuJoCo box：

```python
body = spec.worldbody.add_body(name="cube")
body.add_freejoint(name="cube_joint")
body.add_geom(
  name="cube_geom",
  type=mujoco.mjtGeom.mjGEOM_BOX,
  size=(cube_size,) * 3,
  mass=mass,
)
```

YAM 适配层还做了这些事：

- 把动作缩放改成 `YAM_ACTION_SCALE`。
- 把末端 site 设为 `grasp_site`。
- 把指尖摩擦随机化的 geom 正则设为 `[lr]f_down(6|7|8|9|10|11)_collision`。
- 把非法碰地检测 body 设为 `link_6`。
- 把 viewer 跟随 body 设为 `arm`。
- RGB/Depth 视觉任务会额外添加 `robot/camera_d405` 相机观测。

## 4. Reward 是怎么设定的

奖励配置在 `tasks/manipulation/lift_cube_env_cfg.py`，具体函数在 `tasks/manipulation/mdp/rewards.py`。

### 4.1 核心奖励：staged_position_reward

配置：

```python
"lift": RewardTermCfg(
  func=manipulation_mdp.staged_position_reward,
  weight=1.0,
  params={
    "command_name": "lift_height",
    "object_name": "cube",
    "reaching_std": 0.2,
    "bringing_std": 0.3,
    "asset_cfg": SceneEntityCfg("robot", site_names=("grasp_site",)),
  },
)
```

公式等价于：

```text
reach_error = ||ee_pos - cube_pos||^2
reaching = exp(-reach_error / reaching_std^2)

position_error = ||target_pos - cube_pos||^2
bringing = exp(-position_error / bringing_std^2)

reward = reaching * (1 + bringing)
```

含义：

- `reaching` 鼓励末端靠近木块。
- `bringing` 鼓励木块靠近目标点。
- 两者相乘，意味着只有末端接近木块以后，“把木块送到目标点”的奖励才更有效。
- 这是一种 staged/shaped reward，不需要显式写“夹爪已抓住”的布尔判断。

### 4.2 精细目标奖励：bring_object_reward

配置：

```python
"lift_precise": RewardTermCfg(
  func=manipulation_mdp.bring_object_reward,
  weight=1.0,
  params={
    "command_name": "lift_height",
    "object_name": "cube",
    "std": 0.05,
  },
)
```

公式：

```text
reward = exp(-||target_pos - cube_pos||^2 / std^2)
```

`std=0.05` 比较小，所以这是更尖锐的精确到点奖励。它补充 `lift` 的粗粒度引导。

### 4.3 动作平滑惩罚

```python
"action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01)
```

惩罚相邻动作变化过大，避免策略抖动。

### 4.4 关节限位惩罚

```python
"joint_pos_limits": RewardTermCfg(
  func=mdp.joint_pos_limits,
  weight=-10.0,
  params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
)
```

靠近/超过关节位置限制会被强惩罚。替换机械臂时，XML/MJCF 里的 `<joint range="...">` 很重要。

### 4.5 关节速度 hinge 惩罚

```python
"joint_vel_hinge": RewardTermCfg(
  func=manipulation_mdp.joint_velocity_hinge_penalty,
  weight=-0.01,
  params={
    "max_vel": 0.5,
    "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
  },
)
```

函数计算：

```text
excess = max(|joint_vel| - max_vel, 0)
penalty = sum(excess^2)
```

由于 reward weight 是负数，所以速度超过阈值才扣分。

### 4.6 curriculum：逐步加强速度惩罚

```python
"weight_stages": [
  {"step": 0, "weight": -0.01},
  {"step": 500 * 24, "weight": -0.1},
  {"step": 1000 * 24, "weight": -1.0},
]
```

`num_steps_per_env=24`，所以这里等价于训练到 500/1000 个 PPO iteration 左右后，逐步提高速度约束。

## 5. Observation 是怎么设定的

基础 actor observation：

| 名称 | 函数 | 含义 |
|---|---|---|
| `joint_pos` | `mdp.joint_pos_rel` | 相对默认姿态的关节位置 |
| `joint_vel` | `mdp.joint_vel_rel` | 关节速度 |
| `ee_to_cube` | `ee_to_object_distance` | 末端到木块的向量，转到机器人 base frame |
| `cube_to_goal` | `object_to_goal_distance` | 木块到目标点的向量，转到机器人 base frame |
| `actions` | `mdp.last_action` | 上一步动作 |

其中 `ee_to_object_distance()` 使用：

```python
ee_pos_w = robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)
obj_pos_w = obj.data.root_link_pos_w
distance_vec_w = obj_pos_w - ee_pos_w
distance_vec_b = quat_apply(quat_inv(base_quat_w), distance_vec_w)
```

所以替换机械臂时，末端 `site` 必须准确。YAM 用的是：

```xml
<site name="grasp_site" pos="0 -0.03 0.1247" quat="1 0 0 -1"/>
```

视觉版本 `Mjlab-Lift-Cube-Yam-Rgb/Depth` 会：

- 添加相机 sensor。
- 从 actor observation 中移除 `ee_to_cube` 和 `cube_to_goal` 这种 privileged 信息。
- 添加 `goal_position`，表示目标点在末端坐标系下的位置。
- RGB 版本还会随机化木块颜色。

## 6. Command：木块和目标点怎么采样

`LiftingCommandCfg` 在 `tasks/manipulation/mdp/commands.py`。

YAM 默认使用 dynamic 难度：

```python
difficulty="dynamic",
object_pose_range=LiftingCommandCfg.ObjectPoseRangeCfg(
  x=(0.2, 0.4),
  y=(-0.2, 0.2),
  z=(0.02, 0.05),
  yaw=(-3.14, 3.14),
),
```

目标点范围默认来自 `TargetPositionRangeCfg`：

```python
x=(0.3, 0.5)
y=(-0.2, 0.2)
z=(0.2, 0.4)
```

每次 command resample 时：

1. 采样目标点 `target_pos`。
2. 采样木块初始位置和 yaw。
3. 把木块 root pose 写进仿真。
4. 清零木块速度。

成功条件：

```python
position_error = ||target_pos - object_pos||
success = position_error < success_threshold
```

默认 `success_threshold=0.05`。

如果你要从“抬升木块”改成“放到指定点”，可以主要改：

- `target_position_range`：目标点范围。
- `object_pose_range`：木块起点范围。
- `success_threshold`：放置精度。
- reward：保留 `bring_object_reward`，必要时加入“目标附近低速度”“目标上方高度阶段”“释放后稳定”等项。

## 7. Action 和 actuator 怎么配置

当前任务使用关节位置控制：

```python
JointPositionActionCfg(
  entity_name="robot",
  actuator_names=(".*",),
  scale=0.5,
  use_default_offset=True,
)
```

含义：

- policy 输出归一化动作。
- `JointPositionAction` 会把动作乘以 `scale`，再加默认关节位置 offset。
- 最终写入 robot 的 joint position target。

YAM 中的 `scale` 被替换为按关节计算的 `YAM_ACTION_SCALE`：

```python
YAM_ACTION_SCALE[n] = 0.25 * effort_limit / stiffness
```

这让动作幅度和 actuator 的力矩/刚度关联，避免某些关节动作过大。

YAM actuator 在 `yam_constants.py` 里定义：

- 6 个机械臂关节：`joint1` 到 `joint6`。
- 一个主动夹爪关节：`left_finger`。
- `right_finger` 通过 XML equality 与 `left_finger` 反向耦合。
- 使用 `BuiltinPositionActuatorCfg`，配置 stiffness、damping、effort_limit、armature。

## 8. XML/MJCF 机械臂文件怎么配置

YAM XML：`asset_zoo/robots/i2rt_yam/xmls/yam.xml`。

重要元素：

### 8.1 关节

示例：

```xml
<joint name="joint1" range="-2.61799 3.05433"/>
```

关节名要和 actuator config、初始姿态、action scale、reward joint regex 对得上。

### 8.2 碰撞 geom

项目约定用名字区分碰撞体：

```xml
<geom name="link6_1_collision" class="collision" .../>
<geom name="lf_down6_collision" class="sphere_collision" .../>
```

`yam_constants.py` 的 collision config 会用正则匹配：

```python
geom_names_expr=(".*_collision",)
```

指尖摩擦随机化会匹配：

```python
[lr]f_down(6|7|8|9|10|11)_collision
```

如果你换机械臂，建议也把碰撞 geom 命名成清晰的 `xxx_collision`，指尖接触区域单独可匹配。

### 8.3 末端 site

奖励和观测都依赖末端 site：

```xml
<site name="grasp_site" pos="..." quat="..."/>
```

这个 site 应放在夹爪中间、实际希望对准木块的位置。替换机械臂时，如果 site 偏了，策略学到的“靠近木块”就会偏。

### 8.4 相机

YAM 有 D405 相机：

```xml
<camera name="camera_d405" .../>
```

视觉任务配置里使用：

```python
camera_names = ["robot/camera_d405"]
```

注意 scene attach 后实体会加 prefix，所以 robot 内的 `camera_d405` 在全局名称中是 `robot/camera_d405`。

### 8.5 equality

YAM 夹爪左右手指耦合：

```xml
<equality>
  <joint joint1="left_finger" joint2="right_finger" polycoef="0 -1 0 0 0"/>
</equality>
```

因此只需要控制 `left_finger`。

## 9. 需要模仿学习吗

从当前代码看，这个抓取木块任务是直接强化学习：

- 训练入口是 PPO：`RslRlPpoAlgorithmCfg`。
- 没有 demonstration dataset。
- 没有 behavior cloning loss。
- `scripts/csv_to_npz.py` 和 tracking 任务里有 motion 文件概念，但那是 tracking 任务，不是当前 lift cube manipulation 任务。

是否需要模仿学习取决于任务难度：

- 当前这种小方块、目标点、低维状态观测任务，可以直接 PPO + shaped reward。
- 如果换成复杂夹爪、稀疏奖励、视觉输入、真实机器人迁移，建议用以下方式降低难度：
  - 先用低维 privileged observation 训练。
  - 再训练 RGB/Depth 版本。
  - 或者收集遥操作/规划轨迹做 BC warm-start。
  - 也可以先训练“接近木块”“闭合夹爪”“抬升”“放置”分阶段任务，再合并。

这个项目目前的 YAM lift cube 不是 imitation-first 设计，而是 reward-shaped PPO。

## 10. 如何替换成自己的 URDF/机械臂

MuJoCo 运行的是 MJCF/XML/MjSpec，不直接使用 URDF。你有两条路线：

1. 推荐路线：把 URDF 转成 MuJoCo MJCF，然后整理 XML。
2. 进阶路线：自己写 `spec_fn()`，用 `mujoco.MjSpec()` 程序化生成模型。

当前项目里已有机器人都是通过：

```python
spec = mujoco.MjSpec.from_file(str(XML_PATH))
```

加载 MJCF XML。没有看到直接加载 URDF 的封装。

### 10.1 新建机器人资产目录

建议模仿 YAM：

```text
asset_zoo/robots/my_arm/
  __init__.py
  my_arm_constants.py
  xmls/
    my_arm.xml
    assets/
      *.stl
```

`my_arm.xml` 需要满足：

- mesh 路径通过 `<compiler meshdir="assets"/>`。
- 有合理 inertial、joint range、collision geom。
- 固定基机械臂不要加 freejoint；项目的 `auto_wrap_fixed_base_mocap` 会处理固定基实体包装。
- 加一个末端 site，例如 `<site name="grasp_site" .../>`。
- 夹爪碰撞 geom 单独命名，方便正则匹配和摩擦随机化。
- 如果有相机，添加 `<camera name="...">`。

### 10.2 新建 my_arm_constants.py

结构可以照着 `yam_constants.py`：

```python
from pathlib import Path
import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.os import update_assets
from mjlab.utils.spec_config import CollisionCfg

MY_ARM_XML = MJLAB_SRC_PATH / "asset_zoo" / "robots" / "my_arm" / "xmls" / "my_arm.xml"

def get_assets(meshdir: str) -> dict[str, bytes]:
  assets = {}
  update_assets(assets, MY_ARM_XML.parent / "assets", meshdir)
  return assets

def get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(MY_ARM_XML))
  spec.assets = get_assets(spec.meshdir)
  return spec

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.01),
  joint_pos={
    "joint1": 0.0,
    "joint2": 0.0,
    "gripper_joint": 0.02,
  },
  joint_vel={".*": 0.0},
)

COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  condim={
    ".*finger.*_collision": 6,
    ".*_collision": 3,
  },
  friction={
    ".*finger.*_collision": (1.0, 5e-3, 5e-4),
    ".*_collision": (0.6,),
  },
)

ACTUATORS = (
  BuiltinPositionActuatorCfg(
    target_names_expr=("joint1",),
    stiffness=50.0,
    damping=5.0,
    effort_limit=20.0,
    armature=0.01,
  ),
  # 继续添加其他关节...
)

ARTICULATION = EntityArticulationInfoCfg(
  actuators=ACTUATORS,
  soft_joint_pos_limit_factor=0.9,
)

def get_my_arm_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(COLLISION,),
    spec_fn=get_spec,
    articulation=ARTICULATION,
  )

MY_ARM_ACTION_SCALE = {
  "joint1": 0.05,
  "joint2": 0.05,
  "gripper_joint": 0.01,
}
```

注意：

- `target_names_expr` 必须匹配 XML 中的 joint 名。
- stiffness/damping/effort_limit 初期宁可保守，避免仿真炸。
- 夹爪如果是 mimic 结构，最好在 MJCF 中用 equality 或 tendon 表达清楚。

### 10.3 导出/检查单个机器人

可以用项目脚本导出：

```bash
python -m mjlab.scripts.export_scene my_pkg.robots:get_my_arm_robot_cfg --output-dir /tmp/my_arm_export
```

如果你把函数放在 `mjlab.asset_zoo.robots` 里，也可以给 `scripts/export_scene.py` 加 alias。

检查重点：

- XML 是否能 compile。
- mesh 是否全部找到。
- 关节方向是否正确。
- 默认姿态是否在关节限位内。
- 指尖碰撞体是否真的和木块接触。
- `grasp_site` 是否在夹爪中心。
- actuator 顺序和 action 维度是否符合预期。

### 10.4 新建自己的 manipulation 配置

建议新建：

```text
tasks/manipulation/config/my_arm/
  __init__.py
  env_cfgs.py
  rl_cfg.py
```

`env_cfgs.py` 模仿 YAM：

```python
from mjlab.asset_zoo.robots.my_arm.my_arm_constants import (
  MY_ARM_ACTION_SCALE,
  get_my_arm_robot_cfg,
)
from mjlab.entity import EntityCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensorCfg
from mjlab.tasks.manipulation.config.yam.env_cfgs import get_cube_spec
from mjlab.tasks.manipulation.lift_cube_env_cfg import make_lift_cube_env_cfg

def my_arm_lift_cube_env_cfg(play: bool = False):
  cfg = make_lift_cube_env_cfg()

  cfg.scene.entities = {
    "robot": get_my_arm_robot_cfg(),
    "cube": EntityCfg(spec_fn=get_cube_spec),
  }

  action = cfg.actions["joint_pos"]
  assert isinstance(action, JointPositionActionCfg)
  action.scale = MY_ARM_ACTION_SCALE

  cfg.observations["actor"].terms["ee_to_cube"].params["asset_cfg"].site_names = (
    "grasp_site",
  )
  cfg.rewards["lift"].params["asset_cfg"].site_names = ("grasp_site",)

  fingertip_geoms = r".*finger.*_collision"
  cfg.events["fingertip_friction_slide"].params["asset_cfg"].geom_names = fingertip_geoms
  cfg.events["fingertip_friction_spin"].params["asset_cfg"].geom_names = fingertip_geoms
  cfg.events["fingertip_friction_roll"].params["asset_cfg"].geom_names = fingertip_geoms

  assert cfg.scene.sensors is not None
  for sensor in cfg.scene.sensors:
    if sensor.name == "ee_ground_collision":
      assert isinstance(sensor, ContactSensorCfg)
      sensor.primary.pattern = "your_ee_body_name"

  cfg.viewer.body_name = "your_base_or_arm_body_name"

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.curriculum = {}
    cfg.commands["lift_height"].resampling_time_range = (4.0, 4.0)

  return cfg
```

`rl_cfg.py` 可以先复制 YAM 的 PPO 配置，只改 experiment name：

```python
experiment_name="my_arm_lift_cube"
```

`__init__.py` 注册任务：

```python
from mjlab.tasks.manipulation.rl import ManipulationOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import my_arm_lift_cube_env_cfg
from .rl_cfg import my_arm_lift_cube_ppo_runner_cfg

register_mjlab_task(
  task_id="Mjlab-Lift-Cube-MyArm",
  env_cfg=my_arm_lift_cube_env_cfg(),
  play_env_cfg=my_arm_lift_cube_env_cfg(play=True),
  rl_cfg=my_arm_lift_cube_ppo_runner_cfg(),
  runner_cls=ManipulationOnPolicyRunner,
)
```

由于 `tasks/__init__.py` 会自动 import packages，新增 config 包后一般会自动注册。

## 11. 训练和播放命令

列出任务：

```bash
python -m mjlab.scripts.list_envs
```

训练 YAM：

```bash
python -m mjlab.scripts.train Mjlab-Lift-Cube-Yam \
  --env.scene.num-envs 1024 \
  --gpu-ids 0
```

如果先用 CPU 或少量环境做 smoke test：

```bash
python -m mjlab.scripts.train Mjlab-Lift-Cube-Yam \
  --env.scene.num-envs 4 \
  --gpu-ids none \
  --agent.max-iterations 2
```

播放随机策略看场景是否正常：

```bash
python -m mjlab.scripts.play Mjlab-Lift-Cube-Yam \
  --agent random \
  --num-envs 1 \
  --viewer viser
```

播放训练好的 checkpoint：

```bash
python -m mjlab.scripts.play Mjlab-Lift-Cube-Yam \
  --agent trained \
  --checkpoint-file logs/rsl_rl/yam_lift_cube/<run>/model_<iter>.pt \
  --num-envs 1 \
  --viewer viser
```

导出完整任务场景：

```bash
python -m mjlab.scripts.export_scene Mjlab-Lift-Cube-Yam --output-dir /tmp/yam_lift_cube_scene
```

## 12. 修改成“抓取木块并放到指定点”的建议

当前任务已经是“木块到目标点”的奖励，只是名字叫 `lift_height`，目标点高度默认在 `z=(0.2, 0.4)`，更像抬升到空中目标。

如果你想放到桌面某个点：

1. 把目标点 z 改成桌面高度附近，例如 `z=(0.04, 0.06)`。
2. 把 `object_pose_range` 和 `target_position_range` 分开，保证起点和目标点不要重叠。
3. 增加目标附近稳定奖励：
   - 木块位置误差小。
   - 木块线速度小。
   - 木块角速度小。
4. 可以增加“不要撞桌面/不要末端过低”的终止或惩罚。
5. 如果需要释放动作，夹爪 action 必须包含打开/闭合自由度，且 reward 要允许在目标点附近打开。

推荐分阶段：

- 阶段 A：只学靠近木块。
- 阶段 B：学夹住并抬起。
- 阶段 C：学移动到目标点。
- 阶段 D：学低速放置和释放。

## 13. 调参优先级

替换机械臂后，最常见的问题不是 PPO 参数，而是模型和任务适配：

1. XML 是否能稳定仿真。
2. collision geom 是否合理，尤其指尖。
3. `grasp_site` 是否准确。
4. 初始姿态是否能到达木块。
5. action scale 是否过大或过小。
6. actuator stiffness/damping/effort_limit 是否合理。
7. 木块质量、大小、摩擦是否适合夹爪。
8. reward std 是否和机器人工作空间尺度匹配。

如果训练完全不动：

- 先用 `--agent random` 看动作是否能让机械臂动起来。
- 把 `num_envs=1` 打开 viewer 看接触。
- 临时降低 `joint_vel_hinge` 和 `joint_pos_limits` 权重。
- 增大 `reaching_std`，让接近奖励范围更宽。
- 缩小目标点范围，先训练容易任务。
- 把木块放在固定位置，确认能学会后再随机化。

## 14. 最小替换清单

要替换自己的机械臂，至少完成这些项：

- [ ] URDF 转 MJCF XML，mesh 路径正确。
- [ ] XML 中每个可控 joint 有合理 `range`。
- [ ] XML 中有 `grasp_site` 或等价末端 site。
- [ ] XML 中指尖 collision geom 可被正则匹配。
- [ ] 写 `asset_zoo/robots/my_arm/my_arm_constants.py`。
- [ ] 写 `get_my_arm_robot_cfg()`。
- [ ] 配置 actuator stiffness/damping/effort_limit。
- [ ] 配置初始姿态 `HOME_KEYFRAME`。
- [ ] 写 `tasks/manipulation/config/my_arm/env_cfgs.py`。
- [ ] 替换 `site_names`、`sensor.primary.pattern`、`fingertip_geoms`、`viewer.body_name`。
- [ ] 注册 `Mjlab-Lift-Cube-MyArm`。
- [ ] 用 random/zero agent 打开 viewer 检查场景。
- [ ] 小规模训练 smoke test。
- [ ] 大规模 PPO 训练。

## 15. 一句话总结

这个项目的核心思想是：用 MuJoCo/MJWarp 搭并行仿真，用 `ManagerBasedRlEnvCfg` 把 scene、observation、action、command、reward、termination 组合起来；抓取任务本身通过“末端靠近木块 + 木块靠近目标点”的 shaped reward 直接 PPO 训练，不需要模仿学习。替换机械臂时，主要工作是把自己的 URDF 整理成可用 MJCF，并像 YAM 一样补齐 robot constants、末端 site、指尖碰撞正则、actuator、初始姿态和任务注册。
