"""Ensure the smoke config differs from the formal config only where allowed."""

from pathlib import Path

import yaml


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    formal = yaml.safe_load((root / "configs/train_rl.yaml").read_text())
    smoke = yaml.safe_load((root / "test/configs/test_train_rl.yaml").read_text())
    allowed = {
        ("paths", "output_dir"),
        ("paths", "timestamped_run"),
        ("experiment", "name"),
        ("training", "max_iterations"),
        ("training", "checkpoint_interval"),
    }
    differences = []

    def walk(a, b, prefix=()):
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b)):
                walk(a.get(key), b.get(key), prefix + (key,))
        elif a != b:
            differences.append(prefix)

    walk(formal, smoke)
    assert set(differences) == allowed, f"unexpected config differences: {differences}"
    assert smoke["experiment"]["device"] == formal["experiment"]["device"]
    print("test config differences: PASS")


if __name__ == "__main__":
    main()
