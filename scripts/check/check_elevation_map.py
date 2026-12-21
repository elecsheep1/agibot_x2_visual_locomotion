"""Check the elevation map in Isaac Lab simulation."""

# -- 导入依赖
import argparse
import sys
from pathlib import Path

import gymnasium as gym
import torch

from isaaclab_tasks.utils import (
    add_launcher_args,
    launch_simulation,
    setup_preset_cli,
)

# -- 加载工程模块
ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT / "source/x2_visual_locomotion"),
)

from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import WYS_TASK

# -- 解析启动参数
parser = argparse.ArgumentParser()

add_launcher_args(parser)

args, _ = setup_preset_cli(parser)

# -- 创建环境配置
from isaaclab_tasks.utils import parse_env_cfg

from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.observations import (
    elevation_map,
)

from visualize_elevation_map import plot_elevation_map

cfg = parse_env_cfg(
    WYS_TASK,
    device="cpu",
    num_envs=4,
)

cfg.sim.device = "cpu"
cfg.scene.num_envs = 4

cfg.scene.terrain.terrain_generator.num_rows = 2
cfg.scene.terrain.terrain_generator.num_cols = 4

cfg.seed = 42


# -- 运行物理仿真
with launch_simulation(cfg, args):

    env = gym.make(WYS_TASK, cfg=cfg).unwrapped

    try:
        with torch.inference_mode():

            obs, _ = env.reset()

            robot = env.scene["robot"]
            sensor = env.scene["height_scanner"]

            actions = torch.zeros(
                env.num_envs,
                31,
                device=env.device,
            )

            for _ in range(10):
                env.step(actions)

            # -- Read sensor data
            ray_hits_w = sensor.data.ray_hits_w.torch

            base_pose = robot.data.root_link_pose_w.torch

            height_map = elevation_map(env)

            print("\n========== Tensor Shapes ==========")

            print("Ray hits:", ray_hits_w.shape)
            print("Base pose:", base_pose.shape)
            print("Height map:", height_map.shape)

            print("\n========== Environment 0 ==========")

            print("Base height:", base_pose[0, 2].item())

            print("Center terrain height:", ray_hits_w[0, 346, 2].item())

            print("Center relative height:", height_map[0, 10, 16].item())

            print("Min height:", height_map[0].min().item())
            print("Max height:", height_map[0].max().item())

            print("\n========== Validation ==========")

            assert ray_hits_w.shape == (4, 693, 3)
            assert base_pose.shape == (4, 7)
            assert height_map.shape == (4, 21, 33)

            assert torch.isfinite(height_map).all()

            assert torch.allclose(
                height_map[:, 10, 16],
                ray_hits_w[:, 346, 2] - base_pose[:, 2],
            )

            print("Elevation map OK")

            # -- Visualize all environments
            for env_id in range(env.num_envs):

                plot_elevation_map(
                    height_map=height_map,
                    env_id=env_id,
                    resolution=0.05,
                    save_dir=str(ROOT / "logs/elevation_maps"),
                )

    finally:
        env.close()