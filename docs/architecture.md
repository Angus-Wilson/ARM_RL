# ARM_RL Architecture

This repository is a **robot-arm motion-control RL training project** using rsl_rl and MuJoCo.

- `src/train.py` is the PPO training entry point.
- `src/evaluation/eval.py` loads and evaluates actor checkpoints.
- `src/configuration/train_cfg.py` contains environment configuration dataclasses.
- `env/tasks/savvy_vec_env.py` contains the MuJoCo task implementation.
- `env/assets/` contains robot and scene assets.
- `src/utils/` contains metrics-export utilities.

