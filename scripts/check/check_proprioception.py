"""Check X2 proprioception and WYS observation groups in Isaac Lab."""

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
parser.add_argument("--require-system-state", "--require-fpm", action="store_true",
                    help="Require the WYS system_state group (also checked by default).")

add_launcher_args(parser)

args, _ = setup_preset_cli(parser)

# -- 创建环境配置
from isaaclab_tasks.utils import parse_env_cfg

from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.observations import (
    proprioceptive_state,
)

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


def expected_critic_state(raw):
    expected = raw.clone()
    expected[:, 3:6] *= 0.2
    expected[:, 43:74] *= 0.05
    return expected


def check_wys_system_state(env, obs):
    """Check raw FPM and scaled Critic against the same robot state."""
    state = obs["system_state"]
    assert state.shape == (env.num_envs, 74), state.shape
    assert torch.isfinite(state).all()
    raw = proprioceptive_state(env)
    torch.testing.assert_close(state, raw, rtol=0, atol=1e-6)
    critic = obs["critic"]
    assert critic.shape == (env.num_envs, 900), (critic.shape, env.observation_manager.active_terms["critic"])
    torch.testing.assert_close(critic[:, :74], expected_critic_state(raw), rtol=0, atol=1e-6)


def check_velocity(env, actor, probability=None):
    raw = proprioceptive_state(env)
    for start, scale, bound, amplitude in ((0, 1., .15, 5.), (3, .2, .2, 10.)):
        section = slice(start, start + 3)
        delta = (actor[:, section] - raw[:, section] * scale).abs()
        spike = delta > amplitude * scale / 2
        if probability is not None:
            assert (spike == bool(probability)).all()
        residual = (delta - spike * (amplitude * scale)).abs()
        assert residual.max() <= bound * scale + 1e-5
        assert residual.max() > 1e-5


def check_action_clip(env):
    """Probe observation clipping without stepping physics with extreme commands."""
    manager = env.observation_manager
    action = env.action_manager.action
    saved = action.clone()
    raw = proprioceptive_state(env).clone()
    values = action.new_tensor([-15., -10., -3.5, 0., 2.8, 10., 12.])
    indices = torch.arange(action.numel(), device=action.device).reshape_as(action)
    try:
        for offset in range(len(values)):
            probe = values[(indices + offset) % len(values)]
            action.copy_(probe)
            for group in ("policy", "critic"):
                actual = manager.compute_group(group)[:, 74:105]
                torch.testing.assert_close(actual, probe.clamp(-10, 10), atol=0, rtol=0)
                assert torch.equal(action, probe), group
            torch.testing.assert_close(manager.compute_group("system_state"), raw, atol=1e-6, rtol=0)
    finally:
        action.copy_(saved)
    print("Action clipping OK: 7 values x 31 joints x 4 envs, policy/critic, raw action and FPM preserved")


def check_forced_spikes(env):
    manager = env.observation_manager
    # Use the live configs, including any copies made by ObservationManager.
    noises = [term.noise for term in manager._group_obs_term_cfgs["policy"][:2]]
    original = [noise.spike_probability for noise in noises]
    assert original == [1e-4, 1e-4]
    try:
        for probability in (0., 1.):
            for noise in noises:
                noise.spike_probability = probability
            actor = manager.compute_group("policy")
            check_velocity(env, actor, probability)
            check_wys_system_state(env, {key: manager.compute_group(key) for key in ("system_state", "critic")})
            print(f"Velocity noise p={probability}, scaling and clean Critic/FPM OK")
    finally:
        for noise, value in zip(noises, original):
            noise.spike_probability = value


# -- 运行物理仿真
with launch_simulation(cfg, args):

    env = gym.make(WYS_TASK, cfg=cfg).unwrapped

    try:
        with torch.inference_mode():

            obs, _ = env.reset()
            check_velocity(env, obs["policy"])
            assert "system_state" in obs and "fpm" not in obs, list(obs.keys())
            assert not cfg.observations.system_state.enable_corruption
            assert cfg.observations.system_state.concatenate_terms
            check_wys_system_state(env, obs)

            actions = torch.zeros(
                env.num_envs,
                31,
                device=env.device,
            )

            # -- Run simulation
            for _ in range(10):

                obs, _, _, _, _ = env.step(actions)
                check_velocity(env, obs["policy"])
                check_wys_system_state(env, obs)

            # -- Get proprioceptive state
            state = proprioceptive_state(env)

            print("\n========== State Shape ==========")

            print("Proprioceptive state:", state.shape)
            print("Critic observation:", obs["critic"].shape)

            # -- Split state
            base_lin_vel = state[:, 0:3]
            base_ang_vel = state[:, 3:6]
            projected_gravity = state[:, 6:9]
            velocity_commands = state[:, 9:12]
            joint_pos = state[:, 12:43]
            joint_vel = state[:, 43:74]

            print("\n========== Environment 0 ==========")

            print("Base linear velocity:", base_lin_vel[0])
            print("Base angular velocity:", base_ang_vel[0])
            print("Projected gravity:", projected_gravity[0])
            print("Velocity commands:", velocity_commands[0])

            print("\nJoint positions:")
            print(joint_pos[0])

            print("\nJoint velocities:")
            print(joint_vel[0])

            # -- Validate dimensions
            print("\n========== Validation ==========")

            assert state.shape == (env.num_envs, 74)

            assert torch.isfinite(state).all()

            # -- Validate projected gravity
            gravity_norm = torch.linalg.norm(
                projected_gravity,
                dim=-1,
            )

            print("Gravity norm:", gravity_norm)

            assert torch.allclose(
                gravity_norm,
                torch.ones_like(gravity_norm),
                atol=1e-4,
            )

            expected = expected_critic_state(state)
            for name, section in (("base_ang_vel", slice(3, 6)), ("joint_vel", slice(43, 74))):
                assert state[:, section].abs().max() > 1e-4, f"Inactive velocity test: {name}"
                error = (obs["critic"][:, section] - expected[:, section]).abs().max()
                print(f"Critic {name} scaled max error: {error.item()}")
            print("Proprioceptive state OK")

            # -- Validate critic observations
            print("\n========== Critic Observations ==========")

            critic = obs["critic"]

            print("Critic shape:", critic.shape)

            print(
                "Critic terms:",
                env.observation_manager.active_terms["critic"],
            )

            print(
                "Critic term shapes:",
                env.observation_manager.group_obs_term_dim["critic"],
            )

            assert critic.shape == (env.num_envs, 900)

            assert torch.isfinite(critic).all()

            # -- Split critic observations
            critic_state = critic[:, 0:74]
            critic_actions = critic[:, 74:105]
            critic_heights = critic[:, 105:798]

            print("State shape:", critic_state.shape)
            print("Actions shape:", critic_actions.shape)
            print("Heights shape:", critic_heights.shape)

            # -- Validate proprioceptive state
            assert torch.allclose(
                critic_state,
                expected,
                atol=1e-5,
            )

            # -- Validate previous actions (zero-action test)
            assert torch.allclose(
                critic_actions,
                torch.zeros_like(critic_actions),
                atol=1e-5,
            )

            # -- Validate elevation map
            scanner = env.scene["height_scanner"].data
            hit_z = scanner.ray_hits_w.torch[..., 2]
            assert torch.isfinite(hit_z).all(), "Invalid ray hits in critic check"
            reference_heights = (scanner.pos_w.torch[:, 2:3] - hit_z - 0.5).clamp(-1, 1)

            height_error = (
                critic_heights - reference_heights
            ).abs().max()

            print("Max height error:", height_error.item())

            assert torch.allclose(
                critic_heights,
                reference_heights,
                atol=1e-5,
            )

            print("Critic observations OK")

            # WYS actor terms in order, with width, scale and pre-scale noise bound.
            terms = [
                ("base_lin_vel", 3, 1.0, 0.15),
                ("base_ang_vel", 3, 0.2, 0.2),
                ("projected_gravity", 3, 1.0, 0.05),
                ("velocity_commands", 3, 1.0, 0.0),
                ("joint_pos", 31, 1.0, 0.01),
                ("joint_vel", 31, 0.05, 1.5),
                ("actions", 31, 1.0, 0.0),
            ]
            manager = env.observation_manager
            names = [term[0] for term in terms]
            assert list(manager.active_terms["policy"]) == names + ["foothold_scan"]
            assert list(manager.active_terms["critic"]) == names + ["height_scan", "foothold_scan"]
            assert list(manager.group_obs_term_dim["policy"]) == [(t[1],) for t in terms] + [(102,)]
            assert list(manager.group_obs_term_dim["critic"]) == [(t[1],) for t in terms] + [(693,), (102,)]

            actor = obs["policy"]
            print("\n========== WYS Actor Observations ==========")
            print("Actor shape:", actor.shape)
            assert actor.shape == (env.num_envs, 207)
            assert torch.isfinite(actor).all()
            # First six values were checked separately, including valid spikes.
            raw_actor = torch.cat((state, env.action_manager.action.clamp(-10, 10)), dim=1)
            start = 6
            for name, width, scale, noise in terms[2:]:
                end = start + width
                reference = raw_actor[:, start:end] * scale
                error = (actor[:, start:end] - reference).abs().max().item()
                limit = noise * scale
                print(f"{name:20s} max error {error:.6f}  bound {limit:.6f}")
                assert error <= limit + 1e-5, (name, error, limit)
                if noise:
                    assert error > 1e-5, f"{name} has no observable noise"
                start = end
            print("WYS actor observations OK")
            check_action_clip(env)
            check_forced_spikes(env)
            print("system_state shape:", obs["system_state"].shape)
            print("WYS system_state OK (reset + 10 steps)")

    finally:
        env.close()
