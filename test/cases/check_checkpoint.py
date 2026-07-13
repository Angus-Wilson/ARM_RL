"""Validate a checkpoint produced by the formal training entry point."""

import sys
from pathlib import Path

import torch


def main() -> None:
    path = Path(sys.argv[1])
    assert path.is_file() and path.stat().st_size > 0, f"missing checkpoint: {path}"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    assert "actor_state_dict" in checkpoint, "actor state missing"
    assert checkpoint["actor_state_dict"], "actor state empty"
    print(f"checkpoint: PASS ({path})")


if __name__ == "__main__":
    main()
