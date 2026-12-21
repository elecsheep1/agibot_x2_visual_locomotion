"""Inspect X2 position actions in PhysX without stepping with probe commands."""
import csv
import sys
from pathlib import Path

import gymnasium as gym
import torch
from isaaclab_tasks.utils import launch_simulation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/rsl_rl"))
from runtime import run


def check(cfg, agent, args):
    """Check the 31 X2 joint position actions and export their order."""
    cfg.scene.num_envs = 4
    # Geometry and nominal action checks require the unperturbed reference pose.
    if hasattr(cfg.events, "default_joint_pos_offset"):
        cfg.events.default_joint_pos_offset = None
    terrain = cfg.scene.terrain.terrain_generator
    if terrain is not None:
        terrain.num_rows, terrain.num_cols = 2, 4
    with launch_simulation(cfg, args), torch.inference_mode():
        raw = gym.make(args.task, cfg=cfg)
        try:
            env = raw.unwrapped
            env.reset()
            manager = env.action_manager
            assert list(manager.active_terms) == ["joint_pos"]
            term = manager.get_term("joint_pos")
            robot = env.scene["robot"]
            names = list(term._joint_names)
            assert len(set(names)) == term.action_dim == 31
            assert names == list(robot.joint_names)
            assert term.cfg.use_default_offset and term.cfg.scale == 0.25
            q0 = robot.data.default_joint_pos.torch.clone()
            torch.testing.assert_close(q0, q0[:1].expand_as(q0))
            probe = torch.zeros_like(q0)
            for i in range(31):
                probe.zero_()
                probe[:, i] = probe.new_tensor([0., 1., -1., .5])
                manager.process_action(probe)
                torch.testing.assert_close(term.processed_actions, q0 + .25 * probe, rtol=0, atol=1e-6)
            path = ROOT / "logs/wys_runner/actions.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["action_index", "joint_name", "scale_rad", "default_rad"])
                for i, name in enumerate(names):
                    writer.writerow([i, name, term.cfg.scale, f"{q0[0,i].item():.6f}"])
            print("X2 actions OK", path)
        finally:
            raw.close()


if __name__ == "__main__":
    run(check, training=True)
