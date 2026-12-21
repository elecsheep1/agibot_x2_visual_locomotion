"""Check WYS startup joint references separately from the nominal action offset."""
from types import SimpleNamespace as NS

import gymnasium as gym
import torch
from check_wys_rewards import WYS_TASK, launch_simulation, run
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.symmetry import mirror_joints, mirror_proprioception


def check_limits(func):
    q = torch.zeros(4, 31)
    limits = torch.tensor([-.003, .003]).expand(4, 31, 2)
    fake = NS(scene={"robot": NS(data=NS(default_joint_pos=NS(torch=q),
                                          soft_joint_pos_limits=NS(torch=limits)))})
    func(fake, torch.tensor([1, 3]), (.01, .01))
    func(fake, torch.tensor([2]), (-.01, -.01))
    torch.testing.assert_close(q, torch.tensor([0., .003, -.003, .003])[:,None].expand_as(q))
    print("Subset and both soft limits OK")


def check(cfg, agent, args):
    from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.events import randomize_joint_default_pos
    assert args.task == WYS_TASK
    event = cfg.events.default_joint_pos_offset
    assert event.mode == "startup" and event.func is randomize_joint_default_pos
    assert event.params == {"position_range": (-.01, .01)}
    check_limits(event.func)
    cfg.scene.num_envs = 20
    with launch_simulation(cfg, args), torch.inference_mode():
        raw = gym.make(args.task, cfg=cfg)
        try:
            env = raw.unwrapped
            data = env.scene["robot"].data
            term = env.action_manager.get_term("joint_pos")
            assert list(term._joint_names) == list(env.scene["robot"].joint_names)
            zero = torch.zeros_like(data.default_joint_pos.torch)
            env.action_manager.process_action(zero)
            nominal = term.processed_actions.clone()
            torch.testing.assert_close(nominal, nominal[:1].expand_as(nominal))
            torch.testing.assert_close(mirror_joints(nominal), nominal)
            default = data.default_joint_pos.torch.clone()
            delta = default - nominal
            limits = data.soft_joint_pos_limits.torch
            assert (default >= limits[...,0]).all() and (default <= limits[...,1]).all()
            assert delta.shape == (20, 31) and delta.abs().max() <= .010001
            assert (delta.std(0) > 0).all() and (delta.std(1) > 0).all()
            print("620 offsets OK min/max/mean rad", delta.min().item(), delta.max().item(), delta.mean().item())
            env.reset()
            torch.testing.assert_close(data.default_joint_pos.torch, default)
            for i, action in enumerate((zero, torch.linspace(-.2,.2,31).expand_as(zero), zero)):
                if i == 2:
                    env.episode_length_buf[::2] = env.max_episode_length - 1
                obs, reward, done, timeout, _ = env.step(action)
                assert torch.isfinite(reward).all() and not done.any()
                torch.testing.assert_close(timeout, (torch.arange(20)%2 == 0) & (i == 2))
                torch.testing.assert_close(data.default_joint_pos.torch, default)
                keep = ~timeout
                target = nominal + .25*action
                torch.testing.assert_close(term.processed_actions[keep], target[keep])
                torch.testing.assert_close(data.joint_pos_target.torch[keep], target[keep])
                rel = data.joint_pos.torch - default
                for group in ("critic", "system_state"):
                    torch.testing.assert_close(obs[group][:,12:43], rel)
                assert (obs["policy"][:,12:43] - rel).abs().max() <= .010001
                mirrored = mirror_proprioception(obs["system_state"])
                torch.testing.assert_close(mirrored[:,12:43], mirror_joints(data.joint_pos.torch)-mirror_joints(default))
                torch.testing.assert_close(mirror_proprioception(mirrored), obs["system_state"])
                rm = env.reward_manager
                for group in ("legs","waist","arms"):
                    t = rm.get_term_cfg("joint_deviation_"+group)
                    ids = t.params["asset_cfg"].joint_ids
                    torch.testing.assert_close(t.func(env, **t.params), rel[:,ids].abs().sum(1))
            cmd = env.command_manager.get_command("base_velocity")
            cmd.zero_()
            t = rm.get_term_cfg("stand_still")
            torch.testing.assert_close(t.func(env, **t.params), torch.exp(-rel.abs().sum(1)/2))
            print("Nominal action target, observations, reward references, mirror and resets OK")
        finally:
            raw.close()


if __name__ == "__main__":
    run(check, training=True)
