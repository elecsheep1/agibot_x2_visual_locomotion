"""Stage 5.6: test a standalone WYS reward group in a local CPU PhysX environment."""
import sys
from pathlib import Path

import gymnasium as gym
import torch
from isaaclab_tasks.utils import launch_simulation, load_cfg_from_registry
from isaaclab_tasks.manager_based.locomotion.velocity import mdp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rsl_rl"))
from runtime import run
from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import WYS_TASK
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_rewards import WYSRewardsCfg

VELOCITY = {"command_name": "base_velocity", "std": .5}
EXPECTED = {
    "track_lin_vel_xy_exp": (mdp.track_lin_vel_xy_exp, 1., VELOCITY),
    "track_ang_vel_z_exp": (mdp.track_ang_vel_z_exp, 1., VELOCITY),
    "lin_vel_z_l2": (mdp.lin_vel_z_l2, -.5, {}),
    "ang_vel_xy_l2": (mdp.ang_vel_xy_l2, -.05, {}),
    "dof_torques_l2": (mdp.joint_torques_l2, -1e-5, {}),
    "dof_acc_l2": (mdp.joint_acc_l2, -2.5e-8, {}),
}


def check(cfg, agent, args):
    """Exercise only the six baseline terms, without changing registered tasks."""
    assert args.task == WYS_TASK
    cfg.rewards = WYSRewardsCfg()
    if hasattr(cfg.rewards, "termination_penalty"):
        cfg.rewards.termination_penalty = None
    if hasattr(cfg.rewards, "upright_posture"):
        cfg.rewards.upright_posture = None
    for group in ("legs", "waist", "arms"):
        name = f"joint_deviation_{group}"
        if hasattr(cfg.rewards, name):
            setattr(cfg.rewards, name, None)
    if hasattr(cfg.rewards, "undesired_contacts"):
        cfg.rewards.undesired_contacts = None
    if hasattr(cfg.rewards, "action_rate_l2"):
        cfg.rewards.action_rate_l2 = None
    # Keep the six-term regression independent of the separately tested stand-still term.
    if hasattr(cfg.rewards, "stand_still"):
        cfg.rewards.stand_still = None
    for name, (func, weight, params) in EXPECTED.items():
        term = getattr(cfg.rewards, name)
        assert term.func is func and term.weight == weight and term.params == params, name
    for task in (WYS_TASK, "X2-Velocity-Rough-v0"):
        other = load_cfg_from_registry(task, "env_cfg_entry_point")
        assert other.rewards.track_ang_vel_z_exp.weight == .5
    print("Reward config and task isolation OK")
    cfg.scene.num_envs = 20
    with launch_simulation(cfg, args), torch.inference_mode():
        raw = gym.make(args.task, cfg=cfg)
        try:
            env = raw.unwrapped
            env.reset()
            manager = env.reward_manager
            assert list(manager.active_terms) == list(EXPECTED), manager.active_terms
            peak = torch.zeros(len(EXPECTED), device=env.device)
            for t in range(8):
                action = .12 * torch.sin(torch.arange(31, device=env.device) + t)
                _, reward, done, timeout, _ = env.step(action.repeat(env.num_envs, 1))
                assert not (done | timeout).any()
                values = manager._step_reward
                assert values.shape == (20, 6) and torch.isfinite(values).all()
                assert (values[:, :2] >= 0).all() and (values[:, :2] <= 1.000001).all()
                assert (values[:, 2:] <= 0).all()
                torch.testing.assert_close(reward, values.sum(1) * env.step_dt, atol=1e-6, rtol=1e-5)
                peak = torch.maximum(peak, values.abs().amax(0))
            assert (peak > 0).all(), peak
            print("Peak absolute weighted rates", dict(zip(EXPECTED, peak.tolist())))
            print("WYS six rewards, 20 environments, 8 steps, dt", env.step_dt, "OK")
        finally:
            raw.close()


if __name__ == "__main__":
    run(check, training=True)
