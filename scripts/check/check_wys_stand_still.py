"""Validate the WYS stand-still term with controlled inputs and real PhysX steps."""
from types import SimpleNamespace as NS

import gymnasium as gym
import torch
from check_wys_rewards import EXPECTED, WYS_TASK, WYSRewardsCfg, launch_simulation, run
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.rewards import stand_still_nominal_pose


def check_formula(term):
    commands = torch.tensor([
        [0., 0., 0.], [.06, .06, -.099], [.08, .08, 0.],
        [.1, 0., 0.], [0., -.1, 0.], [0., 0., .1],
        [0., 0., -.1], [0., 0., -.6], [.4, 0., 0.],
    ])
    nominal = torch.linspace(-.3, .4, 31).repeat(len(commands), 1)
    data = NS(joint_pos=NS(torch=nominal.clone()), default_joint_pos=NS(torch=nominal))
    env = NS(scene={"robot": NS(data=data)}, command_manager=NS(get_command=lambda name: commands))
    torch.testing.assert_close(term.func(env, **term.params), torch.tensor([1., 1., 0., 0., 0., 0., 0., 0., 0.]))
    commands = torch.zeros(32, 3)
    nominal = nominal[:1].repeat(32, 1)
    delta = torch.cat([torch.eye(31) * -.4, torch.ones(1, 31) * .1])
    delta[-1, ::2] *= -1
    data.default_joint_pos.torch = nominal
    data.joint_pos.torch = nominal + delta
    ref = torch.tensor([-.2]*31 + [-1.55]).exp()
    torch.testing.assert_close(term.func(env, **term.params), ref)
    print("Standing thresholds, turning, 31 joints and L1 error OK")


def check(cfg, agent, args):
    """Test the seven-term candidate without editing the registered environment."""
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
    term = cfg.rewards.stand_still
    assert term.func is stand_still_nominal_pose and term.weight == 2.5
    assert term.params == {"command_name": "base_velocity", "threshold": .1, "std": 2.}
    check_formula(term)
    for name, (func, weight, params) in EXPECTED.items():
        other = getattr(cfg.rewards, name)
        assert other.func is func and other.weight == weight and other.params == params
    cfg.scene.num_envs = 20
    with launch_simulation(cfg, args), torch.inference_mode():
        raw = gym.make(args.task, cfg=cfg)
        try:
            env = raw.unwrapped
            env.reset()
            manager = env.reward_manager
            assert set(manager.active_terms) == set(EXPECTED) | {"stand_still"}
            idx = manager.active_terms.index("stand_still")
            cmd = env.command_manager.get_command("base_velocity")
            data = env.scene["robot"].data
            for t in range(8):
                # RewardManager runs before CommandManager refreshes the velocity command.
                cmd.zero_()
                cmd[1::4, 2] = -.5
                cmd[2::4, 0] = .1
                cmd[3::4, :2] = .06
                action = .12 * torch.sin(torch.arange(31, device=env.device) + t)
                _, reward, done, timeout, _ = env.step(action.repeat(20, 1))
                assert not (done | timeout).any()
                values = manager._step_reward
                assert values.shape == (20, 7) and torch.isfinite(values).all()
                err = (data.joint_pos.torch - data.default_joint_pos.torch).abs().sum(1)
                ref = 2.5 * torch.exp(-err / 2.)
                ref[1::4] = 0.
                ref[2::4] = 0.
                torch.testing.assert_close(values[:, idx], ref)
                torch.testing.assert_close(reward, values.sum(1) * env.step_dt, atol=1e-6, rtol=1e-5)
            print("WYS seven terms, stand_still and total reward, 20 environments x 8 steps OK")
        finally:
            raw.close()


if __name__ == "__main__":
    run(check, training=True)
