"""Exercise the registered WYS drift event using actual PhysX resets."""
import argparse
import sys
from pathlib import Path

import gymnasium as gym
import torch
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, parse_env_cfg, setup_preset_cli

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import WYS_TASK
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_events import get_wys_drift


from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_observations import (
    get_wys_patch_offsets, wys_bootstrap_footholds, wys_foothold_scan, wys_observation_drift,
)


def check_scans(env, cache):
    """Compare the unified raw scan to direct ray indexing in both frames."""
    from isaaclab.utils.math import quat_apply, quat_inv, yaw_quat

    sensor = env.scene["height_scanner"]
    root = env.scene["robot"].data.root_link_pose_w.torch
    pos, quat = sensor.data.pos_w.torch, sensor.data.quat_w.torch
    hits = sensor.data.ray_hits_w.torch
    assert torch.isfinite(hits).all()
    heights = (pos[:, 2:3] - hits[..., 2] - .5).reshape(-1, 21, 33)
    snapshot = get_wys_drift(env).clone()
    pred = root.new_tensor([0., .1, 0., -.1]).expand(env.num_envs, 4)
    feet = torch.nn.functional.pad(pred.reshape(-1, 2, 2), (0, 1))
    world = root[:, None, :3] + quat_apply(root[:, None, 3:].repeat(1, 2, 1), feet)
    errors = []
    for mode in ("full", "yaw"):
        rotation = quat if mode == "full" else yaw_quat(quat)
        local = quat_apply(quat_inv(rotation[:, None].repeat(1, 2, 1)), world - pos[:, None])
        centers = ((local[..., :2] + snapshot[:, None, :2] + root.new_tensor([.8, .5])) / .05).round().long()
        k = torch.arange(-3, 4, device=env.device)
        x = (centers[..., 0, None, None] + k[:, None]).clamp(0, 32)
        y = (centers[..., 1, None, None] + k[None, :]).clamp(0, 20)
        expected = heights[torch.arange(env.num_envs, device=env.device)[:, None, None, None], y, x].flatten(2)
        scans = {}
        for z in (True, False, False, True):
            drift = wys_observation_drift(env, include_z=z)
            assert torch.equal(drift[:, :2], snapshot[:, :2])
            assert torch.equal(drift[:, 2], snapshot[:, 2] if z else torch.zeros_like(snapshot[:, 2]))
            scan = wys_foothold_scan(env, include_z=z, alignment=mode)
            ref = expected + snapshot[:, None, 2:3] if z else expected
            torch.testing.assert_close(scan.reshape(-1, 2, 51)[..., 2:], ref, atol=1e-6, rtol=0)
            assert wys_bootstrap_footholds(env) is cache[0] and get_wys_patch_offsets(env) is cache[1]
            assert torch.equal(cache[0], pred) and torch.equal(cache[1], cache[2])
            assert scan.shape == (env.num_envs, 102) and torch.isfinite(scan).all()
            assert torch.equal(scan[:, [0, 1, 51, 52]], pred)
            assert torch.equal(snapshot, get_wys_drift(env))
            if z in scans:
                assert torch.equal(scans[z], scan)
            scans[z] = scan
        delta = (scans[True] - scans[False]).reshape(env.num_envs, 2, 51)[..., 2:]
        residual = (delta - snapshot[:, None, 2:3]).abs()
        assert residual.max() < 1e-6, residual.max()
        errors.append(residual.flatten())
    return torch.cat(errors)


def check_registered(env, obs, noise_enabled):
    from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.observations import proprioceptive_state
    manager = env.observation_manager
    for name, width in (("policy", 207), ("critic", 900), ("system_state", 74)):
        assert obs[name].shape == (env.num_envs, width) and torch.isfinite(obs[name]).all()
    torch.testing.assert_close(obs["system_state"], proprioceptive_state(env))
    assert manager.active_terms["policy"][-1] == manager.active_terms["critic"][-1] == "foothold_scan"
    critic = wys_foothold_scan(env, include_z=False, alignment="full").clamp(-1, 1)
    torch.testing.assert_close(obs["critic"][:, 798:], critic)
    torch.testing.assert_close(manager.compute_group("critic"), obs["critic"])
    torch.testing.assert_close(manager.compute_group("system_state"), obs["system_state"])
    raw = wys_foothold_scan(env, include_z=True, alignment="full")
    actual = obs["policy"][:, 105:]
    assert (actual.abs() <= 1).all()
    again = manager.compute_group("policy")
    if not noise_enabled:
        torch.testing.assert_close(actual, raw.clamp(-1, 1))
        torch.testing.assert_close(again, obs["policy"], rtol=0, atol=0)
    else:
        assert (actual >= (raw - .100001).clamp(-1, 1)).all()
        assert (actual <= (raw + .100001).clamp(-1, 1)).all()
        assert not torch.equal(actual, again[:, 105:])
    return (actual - raw.clamp(-1, 1)).clone()


def check_clip(env):
    # Temporarily shift all hit heights after the rollout to force both saturation limits.
    hits = env.scene["height_scanner"].data.ray_hits_w.torch[..., 2]
    saved = hits.clone()
    try:
        for sign in (-1., 1.):
            hits.copy_(env.scene["height_scanner"].data.pos_w.torch[:, 2:3] - .5 - 2 * sign)
            for group, start in (("policy", 105), ("critic", 798)):
                scan = env.observation_manager.compute_group(group)[:, start:].reshape(-1, 2, 51)
                assert (scan[..., 2:] == sign).all()
    finally:
        hits.copy_(saved)
    print("Actor and critic +/-1 clipping OK")


def check(env, limit):
    noisy = env.cfg.observations.policy.enable_corruption
    terms = env.event_manager.active_terms["reset"]
    assert terms.count("wys_drift") == 1
    assert {"reset_base", "reset_robot_joints"} <= set(terms)
    assert len({"constant_disturbance", "base_external_force_torque"} & set(terms)) == 1
    print("Reset events:", terms)
    buf = get_wys_drift(env)
    assert buf.shape == (4, 3) and buf.dtype == torch.float32
    buf.fill_(.25)  # A missing first reset must fail even when limit is zero.
    obs, _ = env.reset()
    noise = [check_registered(env, obs, noisy)]

    def inspect():
        assert get_wys_drift(env) is buf
        assert torch.isfinite(buf).all() and (buf.abs() <= limit).all()
        if limit:
            assert buf.unique(dim=0).shape[0] == env.num_envs
        snapshot = buf.clone()
        for _ in range(3):
            for group in ("policy", "critic"):
                env.observation_manager.compute_group(group)
                assert torch.equal(snapshot, get_wys_drift(env))
        return snapshot

    first = inspect()
    axis = range(-3, 4)
    reference = torch.tensor([[x, y] for x in axis for y in axis], device=env.device)
    cache = wys_bootstrap_footholds(env), get_wys_patch_offsets(env), reference
    errors = [check_scans(env, cache)]
    actions = torch.zeros(4, env.action_manager.total_action_dim, device=env.device)
    for _ in range(10):
        obs, _, terminated, truncated, _ = env.step(actions)
        noise.append(check_registered(env, obs, noisy))
        assert not (terminated | truncated).any()
        assert torch.equal(first, buf)
        errors.append(check_scans(env, cache))
    print("First reset, repeated observation reads and 10 steps OK")

    selected = torch.tensor([False, True, False, True], device=env.device)
    env.episode_length_buf[selected] = env.max_episode_length - 1
    if not limit:
        buf[selected] = .25  # Verify the zero-limit event actually clears these rows.
    before = buf.clone()
    obs, _, terminated, truncated, _ = env.step(actions)
    assert not terminated.any() and torch.equal(truncated.bool(), selected)
    noise.append(check_registered(env, obs, noisy))
    after = inspect()
    errors.append(check_scans(env, cache))
    changed = (after != before).any(dim=1)
    assert torch.equal(changed, selected)
    print("Timeout mask:", truncated.tolist(), "changed:", changed.tolist())
    if not limit:
        buf.fill_(.25)
    before = buf.clone()
    obs, _ = env.reset()
    noise.append(check_registered(env, obs, noisy))
    final = inspect()
    errors.append(check_scans(env, cache))
    noise = torch.cat(noise)
    changed = (noise.amax(0) - noise.amin(0) > 1e-6).sum().item()
    assert changed == (102 if noisy else 0)
    print(f"Registered 207/900/74 OK, varying dimensions={changed}, max noise={noise.abs().max().item():.7f}")
    check_clip(env)
    print("Unified 102D scans, independent ray reference and cache reuse OK")
    residual = torch.cat(errors)
    print(f"Full/yaw actor-critic height checks={residual.numel()} max error={residual.max().item():.9g} m")
    assert (final != before).any(dim=1).all()
    print(f"WYS drift simulation OK limit={limit} full reset max abs={final.abs().max().item():.6f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zero-drift", action="store_true")
    parser.add_argument("--clean", action="store_true", help="Disable drift and policy observation noise")
    add_launcher_args(parser)
    args, _ = setup_preset_cli(parser)
    cfg = parse_env_cfg(WYS_TASK, device="cpu", num_envs=4)
    cfg.seed = 42
    cfg.scene.terrain.terrain_generator.num_rows = 2
    cfg.scene.terrain.terrain_generator.num_cols = 4
    assert cfg.events.wys_drift.params["limit"] == .05
    if args.clean:
        cfg.observations.policy.enable_corruption = False
    if args.zero_drift or args.clean:
        cfg.events.wys_drift.params["limit"] = 0.
    with launch_simulation(cfg, args):
        env = gym.make(WYS_TASK, cfg=cfg).unwrapped
        try:
            with torch.inference_mode():
                check(env, cfg.events.wys_drift.params["limit"])
        finally:
            env.close()
