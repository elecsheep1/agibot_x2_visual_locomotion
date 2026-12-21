"""Verify WYS group reflection against independent joint, ray and patch indices."""
import csv
import sys
from pathlib import Path

import gymnasium as gym
import torch
from isaaclab_tasks.utils import launch_simulation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/rsl_rl"))
from runtime import run
from check_wys_symmetry import reference
from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import WYS_TASK


def build_reference(env):
    with (ROOT / "logs/x2_symmetry/axes.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["joint"] for r in rows] == list(env.scene["robot"].joint_names)
    perm = [int(r["mirror_index"]) for r in rows]
    signs = [int(r["sign"]) for r in rows]
    pattern = env.scene["height_scanner"].cfg.pattern_cfg
    starts, _ = pattern.func(pattern, device="cpu")
    cells = (starts[:, :2] / pattern.resolution).round().long().tolist()
    ids = {tuple(cell): i for i, cell in enumerate(cells)}
    assert len(ids) == len(cells) == 693
    rays = [ids[x, -y] for x, y in cells]

    def expected(x, group):
        out = x.clone()
        out[..., [1, 3, 5, 7, 10, 11]] *= -1
        for start in (12, 43, 74):
            out[..., start:start+31] = x[..., [start+i for i in perm]] * x.new_tensor(signs)
        if group == "critic":
            out[..., 105:798] = x[..., [105+i for i in rays]]
        out[..., -102:] = reference(x[..., -102:])
        return out
    return expected


def verify(env, mirror):
    expected = build_reference(env)
    common = ["base_lin_vel", "base_ang_vel", "projected_gravity", "velocity_commands",
              "joint_pos", "joint_vel", "actions"]
    manager = env.observation_manager

    def compare(x, group):
        saved = x.clone()
        y = mirror(env, x, group)
        torch.testing.assert_close(y, expected(saved, group), rtol=0, atol=0)
        assert torch.equal(x, saved)
        torch.testing.assert_close(mirror(env, y, group), saved, rtol=0, atol=0)

    obs, _ = env.reset()
    for group, width in (("policy", 207), ("critic", 900)):
        terms = common + (["height_scan"] if group == "critic" else []) + ["foothold_scan"]
        assert list(manager.active_terms[group]) == terms
        widths = [3, 3, 3, 3, 31, 31, 31] + ([693] if group == "critic" else []) + [102]
        assert list(manager.group_obs_term_dim[group]) == [(n,) for n in widths]
        assert obs[group].shape == (4, width)
        for shape in ((width,), (0, width), (2, 4, width)):
            x = torch.arange(1, 1+2*torch.Size(shape).numel(), device=env.device, dtype=torch.float64)
            compare(x.reshape(*shape[:-1], 2*width)[..., ::2], group)
    for group, shape in (("policy", (2, 900)), ("critic", (2, 207)), ("system_state", (2, 74)), ("policy", ())):
        try:
            mirror(env, torch.zeros(shape, device=env.device), group)
        except ValueError:
            continue
        raise AssertionError((group, shape))
    for step in range(11):
        if step:
            action = .05 * torch.sin(torch.arange(124, device=env.device).reshape(4, 31) + step)
            obs, *_ = env.step(action)
        for group in ("policy", "critic"):
            compare(obs[group], group)
    print("WYS groups OK: 207/900, reset + 10 steps, nonzero actions, independent references and double mirror")


def check(cfg, agent, args):
    """Validate whole WYS observation groups in four PhysX environments."""
    assert args.task == WYS_TASK
    from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_symmetry import wys_mirror_group

    cfg.scene.num_envs = 4
    terrain = cfg.scene.terrain.terrain_generator
    terrain.num_rows, terrain.num_cols = 2, 4
    with launch_simulation(cfg, args), torch.inference_mode():
        raw = gym.make(args.task, cfg=cfg)
        try:
            verify(raw.unwrapped, wys_mirror_group)
        finally:
            raw.close()


if __name__ == "__main__":
    run(check, training=True)
