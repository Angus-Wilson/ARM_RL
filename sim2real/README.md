# sim2real

Deployment code is isolated from simulation training:

- `export/export_onnx.py`: ONNX exporter.
- `interfaces/deploy_legacy/ros2_inference.py`: existing ROS2 inference implementation.
- `scripts/export_onnx.sh`: config-driven ONNX export entry point.

The ROS2 implementation is retained unchanged and is documented by its own warning as incompatible
with the current 31-observation / 7-action grasp task. Do not run it on hardware until that interface
is separately adapted and validated.
