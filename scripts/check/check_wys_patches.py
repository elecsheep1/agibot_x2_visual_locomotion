"""Verify WYS scans against CPU PhysX maps using synthetic foothold queries."""
import argparse
import sys
from pathlib import Path

import gymnasium as gym
import torch
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, setup_preset_cli

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import WYS_TASK


def verify(maps, predictions, query, scan, resolution, drift):
    """Use individual 2D lookups independent of the vectorized sampling pipeline."""
    n, ny, nx = maps.shape
    assert scan.shape == (n, 102)
    assert torch.isfinite(scan).all()
    # Upstream uses the lower-left map origin before rounding. Read in X-outer, Y-inner order.
    origin = query.new_tensor([-.8, -.5])
    centers = torch.round((query + drift[:, None, :2] - origin) / resolution).long()
    for e in range(n):
        for i, start in enumerate((0, 51)):
            point = predictions[e, 2*i:2*i+2]
            torch.testing.assert_close(scan[e, start:start+2], point, rtol=0, atol=0)
            x, y = centers[e, i].tolist()
            rows = [min(max(y+j, 0), ny-1) for j in range(-3, 4)]
            cols = [min(max(x+j, 0), nx-1) for j in range(-3, 4)]
            expected = maps[e][rows][:, cols] + drift[e, 2]
            actual = scan[e, start+2:start+51].reshape(7, 7)
            torch.testing.assert_close(actual, expected.T, rtol=0, atol=0)


def plot(examples, resolution, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(12, 9), layout="constrained")
    gs = fig.add_gridspec(3, 4, width_ratios=[1.68, 1, 1, 0.06])
    fig.suptitle("X2   /   WYS     •     PhysX   /   7x7 patches   /   Y-fast scan   •   Step 10", fontsize=16)
    colors = ["#fc7526", "#ae1c78"]
    for row, (label, terrain, query, scan) in enumerate(examples):
        ny, nx = terrain.shape
        r = resolution
        lo, hi = float(terrain.min()), float(terrain.max())
        mid = (hi + lo) / 2
        span = max(hi - lo, 0.04)
        style = dict(origin="lower", interpolation="nearest", cmap="cividis",
                     vmin=mid-span/2, vmax=mid+span/2)
        ax = fig.add_subplot(gs[row, 0])
        image = ax.imshow(terrain.numpy(), extent=(-nx*r/2, nx*r/2, -ny*r/2, ny*r/2), **style)
        ax.set_title(label, loc="left", weight="bold")
        ax.set_ylabel("Left  y (m)")
        ax.set_xlabel("Forward  x (m)")
        ax.plot(0, 0, "k+", ms=13, mew=2, zorder=5)
        for i, start in enumerate((0, 51)):
            x, y = query[i].tolist()
            cx, cy = round(x/r)*r, round(y/r)*r
            color = colors[i]
            ax.add_patch(Rectangle((cx-3.5*r, cy-3.5*r), 7*r, 7*r,
                                   fill=False, ec=color, lw=2.3, ls="--" if i else "-"))
            ax.plot(x, y, "o", color=color, mec="white", ms=8)
            patch = scan[start+2:start+51].reshape(7, 7).T  # display rows as Y
            sub = fig.add_subplot(gs[row, i+1])
            sub.imshow(patch.numpy(), **style)
            sub.set_title(f"{['Left', 'Right'][i]}  ({x:+.2f}, {y:+.2f}) m", color=color, weight="bold")
            sub.set_xticks([0, 3, 6], ["-3", "0", "+3"])
            sub.set_yticks([0, 3, 6], ["-3", "0", "+3"])
            sub.set_xlabel("Grid offset  dx")
            sub.add_patch(Rectangle((2.5, 2.5), 1, 1, fill=False, ec=color, lw=2))
        ax.set_xlim(-nx*r/2, nx*r/2)
        ax.set_ylim(-ny*r/2, ny*r/2)
        fig.colorbar(image, cax=fig.add_subplot(gs[row, 3]), label="WYS height observation (m)")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=155)
    plt.close(fig)
    print(output)


def plot_order(output):
    """Show each feature index at its physical (X,Y) location."""
    import matplotlib.pyplot as plt
    from x2_visual_locomotion.utils.grid_sampling import make_patch_offsets

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.9), layout="constrained")
    fig.suptitle("7 × 7   /   Feature index at each grid point", fontsize=16)
    for ax, mode, title in zip(axes, ("xy", "yx"), ("Previous   •   X changes fastest", "WYS   •   Y changes fastest")):
        ids = torch.empty(7, 7, dtype=torch.long)
        for i, (x, y) in enumerate(make_patch_offsets(7, "cpu", ordering=mode).tolist()):
            ids[y+3, x+3] = i
        ax.imshow(ids.numpy(), origin="lower", cmap="viridis", extent=(-3.5, 3.5, -3.5, 3.5))
        for y in range(-3, 4):
            for x in range(-3, 4):
                i = int(ids[y+3, x+3])
                ax.text(x, y, str(i), ha="center", va="center", color="white" if i < 25 else "#102535",
                        bbox=dict(boxstyle="circle", fc="none", ec="white") if i == 24 else None)
        ax.set(title=title, xlabel="Forward X (cells)", ylabel="Left Y (cells)",
               xticks=range(-3, 4), yticks=range(-3, 4))
    fig.savefig(output, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "logs/wys_patches/official.png")
    add_launcher_args(parser)
    args, _ = setup_preset_cli(parser)
    from isaaclab_tasks.utils import parse_env_cfg
    from x2_visual_locomotion.utils.grid_sampling import make_patch_offsets
    from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_observations import wys_elevation_map
    from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_sampling import wys_height_scan, wys_footholds_to_map_xy

    cfg = parse_env_cfg(WYS_TASK, device="cpu", num_envs=4)
    cfg.sim.device = "cpu"
    cfg.scene.num_envs = 4
    cfg.scene.terrain.terrain_generator.num_rows = 2
    cfg.scene.terrain.terrain_generator.num_cols = 4
    cfg.seed = 42
    resolution = cfg.scene.height_scanner.pattern_cfg.resolution
    cases = [
        ("Normal", 3, [0.26, 0.11, 0.51, -0.09]),
        ("Boundary", 3, [-0.71, 0.42, -0.66, -0.38]),
        ("Bootstrap", 3, [0., 0.1, 0., -0.1]),
    ]
    examples = {"full": [], "yaw": []}
    checked = 0
    with launch_simulation(cfg, args):
        env = gym.make(WYS_TASK, cfg=cfg).unwrapped
        try:
            with torch.inference_mode():
                offsets = make_patch_offsets(7, device=env.device, ordering="yx")
                actions = torch.zeros(env.num_envs, 31, device=env.device)
                for step in range(11):
                    obs, *_ = env.step(actions) if step else env.reset()
                    maps = wys_elevation_map(env)
                    assert maps.shape == (4, 21, 33) and torch.isfinite(maps).all()
                    torch.testing.assert_close(maps.flatten(1).clamp(-1, 1), obs["critic"][:, 105:798])
                    root = env.scene["robot"].data.root_link_pose_w.torch
                    sensor = env.scene["height_scanner"].data
                    for mode in examples:
                        for label, e, points in cases:
                            pred = maps.new_tensor(points).expand(env.num_envs, -1)
                            query = wys_footholds_to_map_xy(
                                pred, root[:, :3], root[:, 3:], sensor.pos_w.torch,
                                sensor.quat_w.torch, alignment=mode,
                            )
                            for delta in ([0., 0., 0.], [.034, -.028, .021]):
                                drift = maps.new_tensor(delta).expand(env.num_envs, -1)
                                inputs = maps, pred, query, offsets, drift
                                before = tuple(t.clone() for t in inputs)
                                scan = wys_height_scan(maps, pred, query, offsets, resolution,
                                                       drift=drift if any(delta) else None)
                                repeated = wys_height_scan(maps, pred, query, offsets, resolution,
                                                           drift=drift if any(delta) else None)
                                torch.testing.assert_close(scan, repeated, rtol=0, atol=0)
                                torch.testing.assert_close(inputs, before, rtol=0, atol=0)
                                verify(maps, pred, query, scan, resolution, drift)
                                checked += scan.shape[0] * (scan.shape[1] - 4)
                                if step == 10 and not any(delta):
                                    examples[mode].append((f"{mode.upper()}   /   {label}   /   Env {e}",
                                                           maps[e].clone(), query[e].clone(), scan[e].clone()))
                                    print(mode, label, "query", query[e].tolist())
                # On a copy of the actual map, force all values outside the clip range.
                for shift in (-2., 2.):
                    probe = wys_height_scan(maps + shift, pred, query, offsets, resolution, drift=drift)
                    verify(maps + shift, pred, query, probe, resolution, drift)
                    assert (probe.reshape(4, 2, 51)[..., 2:].abs() > 1).all()
                print("Repeated scans identical and shifted-map unclipped probes OK")
                for mode, rows in examples.items():
                    out = args.output
                    if mode == "yaw":
                        out = out.with_name(out.stem + "_yaw" + out.suffix)
                    plot(rows, resolution, out)
                plot_order(args.output.with_name(args.output.stem + "_order.png"))
                print(f"WYS 102D full/yaw, drift, normal/boundary/bootstrap: {checked} heights OK", flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
