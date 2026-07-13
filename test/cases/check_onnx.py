"""Validate exported ONNX using the formal checkpoint and actor MLP."""

import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from src.evaluation.eval import load_actor


def main() -> None:
    onnx_path = Path(sys.argv[1])
    checkpoint = sys.argv[2]
    assert onnx_path.is_file() and onnx_path.stat().st_size > 0
    model = onnx.load(onnx_path)
    onnx.checker.check_model(model)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].name == "obs"
    assert session.get_outputs()[0].name == "action"
    actor, obs_dim, _ = load_actor(checkpoint, "cpu")
    observation = np.linspace(-0.25, 0.25, obs_dim, dtype=np.float32)[None, :]
    with torch.no_grad():
        torch_output = actor.mlp(torch.from_numpy(observation)).numpy()
    onnx_output = session.run(["action"], {"obs": observation})[0]
    assert onnx_output.shape == torch_output.shape == (1, 7)
    np.testing.assert_allclose(onnx_output, torch_output, rtol=1e-5, atol=1e-6)
    print("onnx checker + runtime parity: PASS")
