"""Validate WYS maps in CPU PhysX. Use --critic to check the wired observation."""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import gymnasium as gym
import torch
from isaaclab_tasks.utils import add_launcher_args, parse_env_cfg, launch_simulation, setup_preset_cli

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import WYS_TASK
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_observations import wys_elevation_map


def check_ordering():
    # Distinct heights reveal accidental transposes even on flat terrain.
    z = torch.arange(15, dtype=torch.float32).reshape(3, 5)
    z[0, :3] = torch.tensor([float("nan"), float("inf"), -float("inf")])
    expected = 1.5 - z
    expected[0, :3] = 1.5
    for order, values in (("xy", z), ("yx", z.T)):
        hits = torch.zeros(1, 15, 3)
        hits[0, :, 2] = values.flatten()
        pattern = NS(ordering=order, resolution=0.05, size=[0.2, 0.1])
        data = NS(ray_hits_w=NS(torch=hits), pos_w=NS(torch=torch.tensor([[0., 0., 2.]])))
        scanner = NS(cfg=NS(pattern_cfg=pattern), data=data)
        result = wys_elevation_map(NS(scene={"height_scanner": scanner}, num_envs=1))
        torch.testing.assert_close(result, expected[None])
    print("WYS synthetic xy/yx, invalid hits and unclipped range OK")


def save_maps(directory, raw, critic):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    directory.mkdir(parents=True, exist_ok=True)
    raw, critic = raw.cpu().numpy(), critic.cpu().numpy()
    np.savez(directory / "step_10.npz", raw=raw, critic=critic)
    lo, hi = float(raw.min()), float(raw.max())
    if hi - lo < 0.01:
        lo, hi = lo - 0.01, hi + 0.01

    def draw(ids, filename):
        fig, axes = plt.subplots(len(ids), 2, figsize=(10, 3.7 * len(ids) + 1),
                                 squeeze=False, layout="constrained")
        fig.suptitle("X2   /   WYS     •     Step 10     •     Lower values mean higher terrain", fontsize=14)
        for row, i in enumerate(ids):
            for ax, title, data in zip(axes[row], ("Raw WYS", "Critic"), (raw[i], critic[i])):
                im = ax.imshow(data, origin="lower", interpolation="nearest", cmap="viridis_r",
                               extent=(-.825, .825, -.525, .525), vmin=lo, vmax=hi)
                ax.scatter(0, 0, s=48, facecolors="none", edgecolors="white", linewidths=2)
                ax.set(title=f"Env {i}   /   {title}     •     Center {data[10, 16]:.3f} m",
                       xlabel="Forward X (m)", ylabel="Left Y (m)",
                       xticks=[-.8, -.4, 0, .4, .8], yticks=[-.5, -.25, 0, .25, .5])
        fig.colorbar(im, ax=axes, shrink=.85, label="Height observation (m)")
        fig.savefig(directory / filename, dpi=145)
        plt.close(fig)

    draw(range(len(raw)), "overview.png")
    for i in range(len(raw)):
        draw([i], f"env_{i}.png")
        print(f"Env {i}: range [{raw[i].min():.5f}, {raw[i].max():.5f}], clipped {(abs(raw[i]) > 1).sum()}")


def check_sim(env, check_critic, output):
    from isaaclab.utils.math import quat_apply_yaw
    y, x = torch.meshgrid(torch.arange(-10, 11), torch.arange(-16, 17), indexing="ij")
    grid = torch.stack((x, y, torch.zeros_like(x)), -1).reshape(1, 693, 3).to(env.device) * 0.05
    critic_errors, xy_errors = [], []
    if check_critic:
        assert env.cfg.observations.critic.height_scan.clip == (-1.0, 1.0)

    sensor = env.scene["height_scanner"]
    robot = env.scene["robot"]
    torso = robot.body_names.index("torso_link")
    obs, _ = env.reset()
    actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    errors = []
    for step in range(11):
        if step:
            obs, *_ = env.step(actions)
        hits = sensor.data.ray_hits_w.torch
        assert hits.shape == (4, 693, 3) and torch.isfinite(hits).all()
        pos = robot.data.body_pose_w.torch[:, torso, :3]
        torch.testing.assert_close(sensor.data.pos_w.torch, pos)
        torch.testing.assert_close(hits[:, 346, :2], pos[:, :2], atol=1e-4, rtol=0)
        quat = robot.data.body_pose_w.torch[:, torso, 3:7]
        offsets = quat_apply_yaw(quat.repeat_interleave(693, 0), grid.repeat(4, 1, 1).reshape(-1, 3))
        xy = offsets.reshape(4, 693, 3)[..., :2] + pos[:, None, :2]
        xy_errors.append((hits[..., :2] - xy).abs().max().item())
        torch.testing.assert_close(hits[..., :2], xy, atol=1e-4, rtol=0)
        expected = pos[:, 2:3] - hits[..., 2] - 0.5
        result = wys_elevation_map(env)
        assert result.shape == (4, 21, 33)
        torch.testing.assert_close(result.flatten(1), expected)
        errors.append((result.flatten(1) - expected).abs().max().item())
        if check_critic:
            critic = obs["critic"][:, 105:798]
            target = expected.clamp(-1, 1)
            torch.testing.assert_close(critic, target)
            critic_errors.append((critic - target).abs().max().item())
    print("Max XY error (m):", max(xy_errors), "max critic error:", max(critic_errors, default=None))
    if output:
        save_maps(output, result, critic.reshape_as(result))
    if check_critic:
        # Exercise both clip limits after the rollout. Restore the sensor buffer even on failure.
        original = hits[:, :3, 2].clone()
        try:
            hits[:, :3, 2] = pos[:, 2:3] - 0.5 - hits.new_tensor([-1.5, 0.25, 1.5])
            probe = env.observation_manager.compute_group("critic")[:, 105:108]
            torch.testing.assert_close(probe, hits.new_tensor([-1., 0.25, 1.]).expand_as(probe))
            print("Critic controlled clip probe OK", probe[0].tolist())
        finally:
            hits[:, :3, 2] = original
    print("WYS torso Z, hit Z, center:", pos[0, 2].item(), hits[0, 346, 2].item(), result[0, 10, 16].item())
    print("WYS reset + 10 steps OK, max error:", max(errors), "critic checked:", check_critic, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--critic", action="store_true")
    parser.add_argument("--plot", action="store_true", help="Check critic and save raw/critic maps")
    add_launcher_args(parser)
    args, _ = setup_preset_cli(parser)
    check_ordering()
    cfg = parse_env_cfg(WYS_TASK, device="cpu", num_envs=4)
    cfg.seed = 42
    cfg.scene.terrain.terrain_generator.num_rows = 2
    cfg.scene.terrain.terrain_generator.num_cols = 4
    with launch_simulation(cfg, args):
        env = gym.make(WYS_TASK, cfg=cfg).unwrapped
        try:
            with torch.inference_mode():
                output = Path(__file__).resolve().parents[2] / "logs/wys_elevation_maps" if args.plot else None
                check_sim(env, args.critic or args.plot, output)
        finally:
            env.close()
