"""Exercise the eighth WYS reward and check per-joint clipping and action history."""
from types import SimpleNamespace as NS

import gymnasium as gym
import torch
from check_wys_rewards import EXPECTED, WYS_TASK, WYSRewardsCfg, launch_simulation, run
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.rewards import action_rate_l2_bounded


def check_formula(term):
    prev = torch.full((8, 31), 2.)
    action = prev.clone()
    action[1, :2] += torch.tensor([3., -4.])
    action[2, :2] += torch.tensor([-5., 5.])
    action[3, :3] += torch.tensor([8., -7., 1.])
    action[4, :3] = torch.tensor([float("nan"), float("inf"), -float("inf")])
    action[5] += 10.
    action[6, -1] -= 1.5
    action[7, :2] += 4.
    before = action.clone()
    env = NS(action_manager=NS(action=action, prev_action=prev))
    expected = torch.tensor([0., 25., 50., 51., 75., 775., 2.25, 32.])
    torch.testing.assert_close(term.func(env, **term.params), expected)
    torch.testing.assert_close(term.func(env, max_delta=2.), torch.tensor([0., 8., 8., 9., 12., 124., 2.25, 8.]))
    torch.testing.assert_close(action, before, equal_nan=True)
    torch.testing.assert_close(prev, torch.full_like(prev, 2.))
    print("Action delta, per-joint bounds, NaN/Inf, custom limit and no mutation OK")


def check(cfg, agent, args):
    """Test the candidate group on all 20 terrain columns, outside the training registry."""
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
    term = cfg.rewards.action_rate_l2
    assert term.func is action_rate_l2_bounded and term.weight == -.01
    assert term.params == {"max_delta": 5.}
    check_formula(term)
    cfg.scene.num_envs = 20
    with launch_simulation(cfg, args), torch.inference_mode():
        raw = gym.make(args.task, cfg=cfg)
        try:
            env = raw.unwrapped
            env.reset()
            rm, am = env.reward_manager, env.action_manager
            assert set(rm.active_terms) == set(EXPECTED) | {"stand_still", "action_rate_l2"}
            idx = rm.active_terms.index("action_rate_l2")
            assert not am.action.any() and not am.prev_action.any()
            last = torch.zeros_like(am.action)
            for t in range(8):
                actions = .15 * torch.sin(torch.arange(31, device=env.device) + t).repeat(20, 1)
                # One simulated joint changes by 6 between steps, each action stays within +/-3.
                actions[::2, -1] = 3. if t % 2 else -3.
                _, reward, done, timeout, _ = env.step(actions)
                assert not (done | timeout).any()
                torch.testing.assert_close(am.action, actions)
                torch.testing.assert_close(am.prev_action, last)
                expected = -.01 * (actions-last).square().clamp_max(25.).sum(1)
                values = rm._step_reward
                assert values.shape == (20, 8) and torch.isfinite(values).all()
                torch.testing.assert_close(values[:, idx], expected)
                torch.testing.assert_close(reward, values.sum(1)*env.step_dt, atol=1e-6, rtol=1e-5)
                last = actions.clone()
            env.reset()
            assert not am.action.any() and not am.prev_action.any()
            print("WYS eight terms, real delta=6, total reward and reset history, 20 x 8 OK")
        finally:
            raw.close()


if __name__ == "__main__":
    run(check, training=True)
