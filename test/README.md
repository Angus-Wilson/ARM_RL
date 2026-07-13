# End-to-End Tests

Run all implemented project workflows with:

```bash
bash test/run_all.sh
```

The test uses the formal RL training, evaluation, TensorBoard, training-report, and ONNX-export entry points. Its only
configuration differences are permitted smoke-test scale changes: one training iteration, checkpoint
save interval one, and `runs_root: test/results/runs`. Model, PPO, task, reward, observation, action,
and runtime device parameters remain identical to `configs/train_rl.yaml`.

This project does not implement BC data collection/training, world-model training, video recording, or
robot dry-run interfaces, so those workflows are intentionally not represented by fake tests. All test
artefacts are isolated under `test/results/`.
