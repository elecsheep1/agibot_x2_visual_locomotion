"""Check official joint groups on X2, one-joint perturbations and PhysX rewards."""
from types import SimpleNamespace as NS

import gymnasium as gym
import torch
from check_wys_rewards import EXPECTED, WYS_TASK, WYSRewardsCfg, launch_simulation, mdp, run


def bilateral(*names):
    return {f"{side}_{name}_joint" for side in ("left", "right") for name in names}


GROUPS = {
    "joint_deviation_legs": (-1., bilateral("hip_roll", "hip_yaw")),
    "joint_deviation_waist": (-1., {"waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint"}),
    "joint_deviation_arms": (-.1, bilateral("shoulder_pitch", "shoulder_roll", "shoulder_yaw",
                                            "elbow", "wrist_yaw", "wrist_pitch", "wrist_roll")),
}
EXCLUDED = bilateral("hip_pitch", "knee", "ankle_pitch", "ankle_roll") | {"head_yaw_joint", "head_pitch_joint"}


def check_groups(env):
    robot, manager = env.scene["robot"], env.reward_manager
    names = list(robot.joint_names)
    assert len(names) == len(set(names)) == 31
    assert set(manager.active_terms) == set(EXPECTED) | {"stand_still", "action_rate_l2", "undesired_contacts"} | set(GROUPS)
    nominal = robot.data.default_joint_pos.torch[:1].repeat(64, 1)
    eye = torch.eye(31, device=env.device) * .2
    mixed = torch.full_like(eye[:1], .1)
    mixed[:, ::2] *= -1
    delta = torch.cat([eye, -eye, mixed, torch.zeros_like(mixed)])
    data = NS(joint_pos=NS(torch=nominal + delta), default_joint_pos=NS(torch=nominal))
    fake = NS(scene={"robot": NS(data=data)})
    used = set()
    for key, (weight, expected) in GROUPS.items():
        term = manager.get_term_cfg(key)
        assert term.func is mdp.joint_deviation_l1 and term.weight == weight
        asset = term.params["asset_cfg"]
        ids = list(asset.joint_ids)
        actual = {names[i] for i in ids}
        assert asset.name == "robot" and len(ids) == len(expected) and actual == expected, (key, actual ^ expected)
        assert used.isdisjoint(actual)
        used.update(actual)
        unit = [.2 if name in expected else 0. for name in names]
        target = nominal.new_tensor(unit * 2 + [.1 * len(expected), 0.])
        torch.testing.assert_close(term.func(fake, **term.params), target)
        print(key, "IDs", ids, "OK")
    assert set(names) - used == EXCLUDED
    print("31 positive and negative probes, mixed signs and nominal pose OK")


def check(cfg, agent, args):
    """Use the 12 candidate terms only in this test environment."""
    assert args.task == WYS_TASK
    cfg.rewards = WYSRewardsCfg()
    if hasattr(cfg.rewards, "termination_penalty"):
        cfg.rewards.termination_penalty = None
    if hasattr(cfg.rewards, "upright_posture"):
        cfg.rewards.upright_posture = None
    cfg.scene.num_envs = 20
    with launch_simulation(cfg, args), torch.inference_mode():
        raw = gym.make(args.task, cfg=cfg)
        try:
            env = raw.unwrapped
            env.reset()
            check_groups(env)
            robot, rm = env.scene["robot"], env.reward_manager
            peak = dict.fromkeys(GROUPS, 0.)
            for t in range(8):
                action = .12 * torch.sin(torch.arange(31, device=env.device) + t)
                _, reward, done, timeout, _ = env.step(action.repeat(20, 1))
                assert not (done | timeout).any()
                values = rm._step_reward
                assert values.shape == (20, 12) and torch.isfinite(values).all()
                delta = (robot.data.joint_pos.torch - robot.data.default_joint_pos.torch).abs()
                for key, (weight, expected) in GROUPS.items():
                    col = values[:, rm.active_terms.index(key)]
                    target = weight * sum(delta[:, robot.joint_names.index(name)] for name in sorted(expected))
                    torch.testing.assert_close(col, target)
                    peak[key] = max(peak[key], col.abs().max().item())
                torch.testing.assert_close(reward, values.sum(1)*env.step_dt, atol=1e-6, rtol=1e-5)
            assert min(peak.values()) > 0, peak
            print("WYS 12 rewards, 20 environments x 8 steps OK", peak)
        finally:
            raw.close()


if __name__ == "__main__":
    run(check, training=True)
