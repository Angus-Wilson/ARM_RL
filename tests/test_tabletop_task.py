import os
import xml.etree.ElementTree as ET

from env.tasks.savvy_vec_env import SavvyVecEnv
from src.configuration.train_cfg import EnvCfg


def test_tabletop_assets_and_task_ids_exist():
    xml_path = os.path.join('env', 'assets', 'xml', 'savvy_dual_arm.xml')
    assert os.path.exists(xml_path), 'MuJoCo XML should exist'

    tree = ET.parse(xml_path)
    root = tree.getroot()
    body_names = {body.attrib.get('name') for body in root.findall('.//body')}

    assert 'table' in body_names, 'table body should be defined in XML'
    assert 'cube' in body_names, 'cube body should be defined in XML'
    assert 'target' in body_names, 'target body should be defined in XML'

    env = SavvyVecEnv(cfg=EnvCfg(num_envs=1, control_freq=50, sim_freq=500), device='cpu')
    assert hasattr(env, 'cube_body_id'), 'env should expose cube body id'
    assert hasattr(env, 'target_body_id'), 'env should expose target body id'
    assert hasattr(env, 'gripper_open'), 'env should track gripper state'
