"""Import only canonical project modules; no algorithm is reimplemented here."""

from env.tasks.savvy_vec_env import SavvyVecEnv
from sim2real.export.export_onnx import infer_dims_from_checkpoint
from src.configuration.train_cfg import EnvCfg
from src.evaluation.eval import load_actor
from src.train import load_yaml_config, make_train_cfg
from src.utils.training_report import export_training_report


def main() -> None:
    assert SavvyVecEnv and EnvCfg and load_actor and infer_dims_from_checkpoint
    assert load_yaml_config and make_train_cfg and export_training_report
    print("canonical imports: PASS")


if __name__ == "__main__":
    main()
