"""Compare full and yaw-only projections against measured X2 ray-grid axes."""
import argparse
import sys
from pathlib import Path

import gymnasium as gym
import torch
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, parse_env_cfg, setup_preset_cli

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import WYS_TASK
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_sampling import (
    wys_footholds_to_base_xyz, wys_footholds_to_map_xy,
)
from x2_visual_locomotion.utils.frame_transforms import (
    points_base_to_world,
)
from x2_visual_locomotion.utils.grid_sampling import xy_to_grid


def check(env):
    sensor = env.scene["height_scanner"]
    cfg = sensor.cfg
    assert cfg.ray_alignment == "yaw" and cfg.pattern_cfg.ordering == "xy"
    r = cfg.pattern_cfg.resolution
    assert r == 0.05 and list(cfg.pattern_cfg.size) == [1.6, 1.0]
    env.reset()
    from isaaclab.utils.math import quat_apply, quat_inv
    official_errors = []
    history = []
    nearest = []
    actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    for step in range(11):
        if step:
            env.step(actions)
        hits = sensor.data.ray_hits_w.torch[..., :2].reshape(-1, 21, 33, 2)
        assert torch.isfinite(hits).all()
        origin = hits[:, 10, 16]
        # Use the grid edges to measure its axes without reading any quaternion.
        ex = (hits[:, 10, -1] - hits[:, 10, 0]) / (32 * r)
        ey = (hits[:, -1, 16] - hits[:, 0, 16]) / (20 * r)
        basis = torch.stack((ex, ey), dim=-1)
        root = env.scene["robot"].data.root_link_pose_w.torch
        pred = root.new_tensor([0., .1, 0., -.1]).expand(env.num_envs, 4)
        world = points_base_to_world(wys_footholds_to_base_xyz(pred), root[:, :3], root[:, 3:])
        ref = (world[..., :2] - origin[:, None]) @ basis
        assert (ref.abs() < ref.new_tensor([.8, .5])).all()
        pos, q = sensor.data.pos_w.torch, sensor.data.quat_w.torch
        args = pred, root[:, :3], root[:, 3:], pos, q
        full = wys_footholds_to_map_xy(*args)
        feet = torch.nn.functional.pad(pred.reshape(-1, 2, 2), (0, 1))
        world_ref = quat_apply(root[:, None, 3:].repeat(1, 2, 1), feet) + root[:, None, :3]
        official = quat_apply(quat_inv(q[:, None].repeat(1, 2, 1)), world_ref - pos[:, None])[..., :2]
        torch.testing.assert_close(full, official, atol=1e-5, rtol=0)
        official_errors.append((full - official).abs().max().item())
        # Brute-force nearest ray, independent of the projection and grid rounding.
        delta = hits.flatten(1, 2)[:, None] - world[:, :, None, :2]
        index = delta.square().sum(-1).argmin(-1)
        nearest.append(torch.stack((index % 33, index // 33), dim=-1))
        yaw = wys_footholds_to_map_xy(*args, alignment="yaw")
        history.append(torch.stack((ref, full, yaw)))
    print("Full vs official max component error (m):", max(official_errors))
    ref, full, yaw = torch.cat(history, dim=1)
    for name, xy in (("full", full), ("yaw", yaw)):
        error = (xy - ref).norm(dim=-1)
        cells = xy_to_grid(xy, (21, 33), r)
        measured = torch.cat(nearest)
        mismatch = (cells != measured).any(dim=-1)
        if name == "yaw":
            torch.testing.assert_close(cells, measured)
        print(f"{name}: mean={error.mean():.7f} m max={error.max():.7f} m "
              f"grid mismatch={mismatch.sum().item()}/{mismatch.numel()}")
    torch.testing.assert_close(yaw, ref, rtol=0, atol=1e-5)
    print("WYS ray-grid alignment OK", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_launcher_args(parser)
    args, _ = setup_preset_cli(parser)
    cfg = parse_env_cfg(WYS_TASK, device="cpu", num_envs=4)
    cfg.seed = 42
    cfg.scene.terrain.terrain_generator.num_rows = 2
    cfg.scene.terrain.terrain_generator.num_cols = 4
    with launch_simulation(cfg, args):
        env = gym.make(WYS_TASK, cfg=cfg).unwrapped
        try:
            with torch.inference_mode():
                check(env)
        finally:
            env.close()
