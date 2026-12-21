"""Validate X2 root-to-lowest-ankle reward using synthetic poses and all terrain columns."""
from types import SimpleNamespace as NS

import gymnasium as gym
import torch
from check_wys_rewards import EXPECTED, WYS_TASK, WYSRewardsCfg, launch_simulation, run
from check_wys_joint_deviation import GROUPS
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.rewards import upright_posture


def verify_formula(term):
    # Include a non-foot below both ankles, translated worlds and either support foot.
    root = torch.zeros(7, 3)
    feet = torch.zeros(7, 3, 3)
    base = torch.tensor([0., 0., 0., 0., 2., -2., 1.])
    root[:, 2] = base + torch.tensor([.55, .61, .49, .43, .49, .49, .55])
    feet[:, 0, 2] = base - 1.
    feet[:, 1:, 2] = base[:, None]
    feet[4, 1, 2] += .2
    feet[5, 2, 2] += .2
    feet[6, 1, 2] += .3
    data = NS(root_pos_w=NS(torch=root), body_pos_w=NS(torch=feet))
    fake = NS(scene={"robot": NS(data=data)})
    result = term.func(fake, asset_cfg=NS(name="robot", body_ids=[1, 2]), target_height=.55, std=.06)
    torch.testing.assert_close(result, torch.tensor([0., 0., -1., -4., -1., -1., 0.]).exp())
    print("Threshold, below/above target, foot swap and translation OK")


def check(cfg, agent, args):
    """Do not change the registered training reward set."""
    assert args.task == WYS_TASK
    cfg.rewards = WYSRewardsCfg()
    if hasattr(cfg.rewards, "termination_penalty"):
        cfg.rewards.termination_penalty = None
    term = cfg.rewards.upright_posture
    assert term.func is upright_posture and term.weight == .25
    assert term.params["target_height"] == .55 and term.params["std"] == .06
    verify_formula(term)
    cfg.scene.num_envs = 20
    with launch_simulation(cfg, args), torch.inference_mode():
        raw = gym.make(args.task, cfg=cfg)
        try:
            env = raw.unwrapped
            env.reset()
            rm, robot = env.reward_manager, env.scene["robot"]
            assert set(rm.active_terms) == set(EXPECTED) | set(GROUPS) | {
                "stand_still", "action_rate_l2", "undesired_contacts", "upright_posture"}
            idx = rm.active_terms.index("upright_posture")
            asset = rm.get_term_cfg("upright_posture").params["asset_cfg"]
            ids = [robot.body_names.index(s + "_ankle_roll_link") for s in ("left", "right")]
            assert asset.name == "robot" and sorted(asset.body_ids) == sorted(ids)
            print("Ankle IDs", ids)
            heights = []
            for t in range(8):
                action = .12 * torch.sin(torch.arange(31, device=env.device) + t)
                _, reward, done, timeout, _ = env.step(action.repeat(20, 1))
                assert not (done | timeout).any()
                values = rm._step_reward
                assert values.shape == (20, 13) and torch.isfinite(values).all()
                ankle = robot.data.body_link_pose_w.torch[:, ids, 2]
                h = robot.data.root_link_pose_w.torch[:, 2] - torch.minimum(ankle[:,0], ankle[:,1])
                heights.append(h.clone())
                ref = torch.where(h >= .55, 1., torch.exp(-((.55 - h)/.06)**2))
                torch.testing.assert_close(values[:, idx], .25*ref)
                torch.testing.assert_close(reward, values.sum(1)*env.step_dt, atol=1e-6, rtol=1e-5)
            h = torch.stack(heights)
            print("Height min/max", h.min().item(), h.max().item())
            print("WYS 13 terms, 20 columns x 8 steps OK")
        finally:
            raw.close()


if __name__ == "__main__":
    run(check, training=True)
