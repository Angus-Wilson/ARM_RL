"""Validate canonical paths without invoking training logic."""

from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    required = [
        root / "scripts" / "train_rl.sh",
        root / "scripts" / "eval.sh",
        root / "scripts" / "training_report.sh",
        root / "scripts" / "tensorboard.sh",
        root / "configs" / "train_rl.yaml",
        root / "configs" / "eval.yaml",
        root / "configs" / "training_report.yaml",
        root / "configs" / "tensorboard.yaml",
        root / "src" / "train.py",
        root / "env" / "tasks" / "savvy_vec_env.py",
        root / "env" / "assets" / "xml" / "savvy_dual_arm.xml",
        root / "sim2real" / "scripts" / "export_onnx.sh",
    ]
    missing = [str(path.relative_to(root)) for path in required if not path.exists()]
    assert not missing, f"missing canonical paths: {missing}"
    for legacy in ("train.py", "eval.py", "train.sh", "cfg", "envs", "deploy", "config", "src/utils/generate_training_report.py"):
        assert not (root / legacy).exists(), f"legacy path remains: {legacy}"
    print("canonical paths: PASS")


if __name__ == "__main__":
    main()
