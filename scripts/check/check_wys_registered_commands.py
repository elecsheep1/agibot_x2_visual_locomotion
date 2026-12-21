"""Test the registered WYS command without replacing the command configuration."""
import math
import sys

import gymnasium as gym
import torch
from isaaclab_tasks.utils import launch_simulation, load_cfg_from_registry
from check_wys_commands import WYS_TASK, run, verify
from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import TASKS
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.commands import (
    TurnInPlaceVelocityCommandCfg, make_turn_in_place_command,
)


def check_distribution(env, term):
    ids = torch.arange(env.num_envs, device=env.device)
    samples = torch.empty(10000, env.num_envs, 6, device=env.device)
    for row in samples:
        term._resample_command(ids)
        row[:, :3] = term.command
        row[:, 3] = term.heading_target
        row[:, 4] = term.is_standing_env
        row[:, 5] = term.is_turning_env
        assert term.is_heading_env.all()
    samples = samples.flatten(0, 1)
    n = len(samples)
    for col, bound in enumerate((1., .5, 1., math.pi)):
        x = samples[:, col]
        assert x.abs().max() <= bound
        bins = torch.histc(x, bins=10, min=-bound, max=bound)
        assert (bins - n/10).abs().max() < 6 * math.sqrt(n*.09), bins
    standing, turning = samples[:, 4:].bool().unbind(1)
    for name, mask, p in (("standing", standing, .02), ("turning mask", turning, .02),
                          ("overlap", standing & turning, .0004),
                          ("turn only", turning & ~standing, .0196),
                          ("walking", ~(standing | turning), .9604)):
        count = int(mask.sum())
        assert abs(count - n*p) < 6*math.sqrt(n*p*(1-p)), (name, count)
        print(f"{name}: {count}/{n} ({count/n:.3%})")
    term.is_standing_env.zero_()
    term.is_turning_env.fill_(True)
    term.heading_target[:] = term.robot.data.heading_w.torch + term.command.new_tensor(
        [2.6, -2.6, 2*math.pi-.4, .6-2*math.pi])
    term._update_command()
    torch.testing.assert_close(term.command[:, 2], term.command.new_tensor([1., -1., -.2, .3]), atol=1e-6, rtol=0)
    assert not term.command[:, :2].any()
    print("Raw sampling, yaw wrapping and saturation OK")


def check_reset(env, term):
    env.reset()
    dt = env.step_dt
    assert math.isclose(dt, .02)
    ids = torch.arange(env.num_envs, device=env.device)
    term._resample(ids)
    def snapshot():
        return torch.stack((term.heading_target, term.is_standing_env, term.is_turning_env), dim=1)
    old, counter = snapshot(), term.command_counter.clone()
    # Advance the real command timer with a fixed pose to avoid unrelated fall resets.
    for step in range(1, 502):
        term.compute(dt)
        if not torch.equal(counter, term.command_counter):
            break
        assert torch.equal(snapshot(), old)
    assert step in (500, 501) and torch.equal(term.command_counter, counter+1)
    assert (old[:, 0] != term.heading_target).all()
    print(f"Command timer OK: {step} ticks at {dt}s")
    old = snapshot()
    term.time_left.fill_(5.)
    env.episode_length_buf[1::2] = env.max_episode_length - 1
    obs, _, terminated, timeout, _ = env.step(torch.zeros(4, 31, device=env.device))
    reset = ids % 2 == 1
    assert torch.equal(timeout.bool(), reset) and not terminated.any()
    assert torch.equal(snapshot()[~reset], old[~reset])
    assert (term.heading_target[reset] != old[reset, 0]).all()
    assert (term.command_counter[reset] == 1).all()
    torch.testing.assert_close(term.time_left, torch.where(reset, 10., 5.) - dt)
    for group in ("policy", "critic", "system_state"):
        torch.testing.assert_close(obs[group][:, 9:12], term.command)
    prev = term.heading_target.clone()
    env.reset()
    assert (prev != term.heading_target).all()
    assert (term.command_counter == 1).all()
    print("Actual timeout reset [1,3], unaffected [0,2], three groups and full reset OK")


def check(cfg, agent, args):
    """Check registration, task isolation and the runtime command in four environments."""
    assert args.task == WYS_TASK
    cmd = cfg.commands.base_velocity
    assert isinstance(cmd, TurnInPlaceVelocityCommandCfg), "Missing WYS turn-in-place registration"
    assert cmd.class_type == f"{make_turn_in_place_command.__module__}:make_turn_in_place_command"
    assert cmd.asset_name == "robot" and cmd.debug_vis
    assert tuple(cmd.resampling_time_range) == (10., 10.)
    assert (cmd.rel_standing_envs, cmd.rel_turning_envs, cmd.rel_heading_envs) == (.02, .02, 1.)
    assert cmd.heading_command and cmd.heading_control_stiffness == .5
    for name, limit in (("lin_vel_x", 1.), ("lin_vel_y", .5), ("ang_vel_z", 1.), ("heading", math.pi)):
        assert tuple(getattr(cmd.ranges, name)) == (-limit, limit), name
    for task in TASKS:
        if task != WYS_TASK:
            other = load_cfg_from_registry(task, "env_cfg_entry_point").commands.base_velocity
            assert not isinstance(other, TurnInPlaceVelocityCommandCfg), task
            assert other.class_type != cmd.class_type, task
    assert "pxr.UsdGeom" not in sys.modules
    cfg.scene.num_envs = 4
    gen = cfg.scene.terrain.terrain_generator
    gen.num_rows, gen.num_cols = 2, 4
    with launch_simulation(cfg, args), torch.inference_mode():
        raw = gym.make(args.task, cfg=cfg)
        try:
            verify(raw.unwrapped)
            term = raw.unwrapped.command_manager.get_term("base_velocity")
            check_distribution(raw.unwrapped, term)
            check_reset(raw.unwrapped, term)
            print("Registered WYS commands OK: ranges, probabilities, task isolation and PhysX")
        finally:
            raw.close()


if __name__ == "__main__":
    run(check, training=True)
