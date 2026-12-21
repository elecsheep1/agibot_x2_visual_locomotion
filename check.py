"""Exercise the real environment on CPU and record its ordered policy interface."""
import argparse
import json
from pathlib import Path

import gymnasium as gym
import torch
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, setup_preset_cli
from launch import TASK

parser = argparse.ArgumentParser()
add_launcher_args(parser)
args, _ = setup_preset_cli(parser)
from isaaclab_tasks.utils import parse_env_cfg

cfg = parse_env_cfg(TASK, device="cpu", num_envs=4)
cfg.sim.device = "cpu"
cfg.scene.num_envs = 4
cfg.scene.terrain.terrain_generator.num_rows = 2
cfg.scene.terrain.terrain_generator.num_cols = 4
cfg.seed = 42
with launch_simulation(cfg, args):
    env = gym.make(TASK, cfg=cfg).unwrapped
    try:
        with torch.inference_mode():
            obs, _ = env.reset()
            robot = env.scene["robot"]
            sensor = env.scene["contact_forces"]
            feet, names = sensor.find_bodies(".*_ankle_roll_link")
            assert len(feet) == 2, names
            peak = torch.zeros(2)
            spread = 0.0
            frames = []
            for _ in range(32):
                obs, reward, *_ = env.step(torch.zeros(4, 31))
                for key, size in (("policy", 102), ("depth", 3072), ("critic", 292)):
                    assert obs[key].shape == (4, size) and torch.isfinite(obs[key]).all(), key
                assert torch.isfinite(reward).all()
                frames.append(obs["depth"].clone())
                spread = max(spread, obs["depth"].std(dim=1).max().item())
                force = sensor.data.net_forces_w.torch[:, feet, 2].abs().amax(dim=0)
                peak = torch.maximum(peak, force)
            changes = sum(not torch.equal(a, b) for a, b in zip(frames, frames[1:]))
            print("Depth updates", changes)
            assert changes >= 10
            print("Depth std, foot peak force [N]", spread, peak)
            assert spread > 0.001 and (peak > 1).all()
            interface = {
                "joint_names": list(robot.joint_names),
                "default_joint_pos_rad": robot.data.default_joint_pos.torch[0].tolist(),
                "action_scale": cfg.actions.joint_pos.scale,
                "policy_terms": env.observation_manager.active_terms["policy"],
                "policy_term_shapes": env.observation_manager.group_obs_term_dim["policy"],
                "depth_hw": [48, 64],
                "depth_max_m": cfg.scene.depth_camera.max_distance,
                "control_period_s": env.step_dt,
            }
            Path("interface.json").write_text(json.dumps(interface, indent=2) + "\n")
            print("X2 interface OK")
    finally:
        env.close()
