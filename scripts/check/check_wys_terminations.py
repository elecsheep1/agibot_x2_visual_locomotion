"""Stage 5.6.7. Check candidate WYS terminations and reward before registration."""
from types import SimpleNamespace as NS

import gymnasium as gym
import torch
from check_wys_rewards import WYS_TASK, WYSRewardsCfg, launch_simulation, mdp, run
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.terminations import nan_physics_state
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_terminations import WYSTerminationsCfg


def verify_invalid_state():
    # Keep non-finite values out of PhysX.
    fields = {"root_pos_w": 3, "root_lin_vel_b": 3, "joint_pos": 31, "joint_vel": 31}
    data = NS(**{k: NS(torch=torch.zeros(5, n)) for k, n in fields.items()})
    fake = NS(scene={"robot": NS(data=data)})
    for value in (float("nan"), float("inf"), -float("inf")):
        for i, k in enumerate(fields):
            x = getattr(data, k).torch
            x[i, -1] = value
            torch.testing.assert_close(nan_physics_state(fake), torch.arange(5) == i)
            x.zero_()
    print("Four state fields, NaN and +/-Inf isolation OK")


def check(cfg, agent, args):
    assert args.task == WYS_TASK
    cfg.rewards = WYSRewardsCfg()
    cfg.terminations = WYSTerminationsCfg()
    verify_environment(cfg, args)


def verify_environment(cfg, args):
    t = cfg.terminations
    assert t.time_out.func is mdp.time_out and t.time_out.time_out
    assert t.bad_orientation.func is mdp.bad_orientation and not t.bad_orientation.time_out
    assert t.bad_orientation.params == {"limit_angle": .7}
    assert t.nan_state.func is nan_physics_state and not t.nan_state.time_out
    penalty = cfg.rewards.termination_penalty
    assert penalty.func is mdp.is_terminated and penalty.weight == -20.
    verify_invalid_state()
    cfg.scene.num_envs = 20
    with launch_simulation(cfg, args), torch.inference_mode():
        raw = gym.make(args.task, cfg=cfg)
        try:
            env = raw.unwrapped
            env.reset()
            robot, rm = env.scene["robot"], env.reward_manager
            assert set(env.termination_manager.active_terms) == {"time_out", "bad_orientation", "nan_state"}
            assert len(rm.active_terms) == 14 and "undesired_contacts" in rm.active_terms
            idx = rm.active_terms.index("termination_penalty")
            pose = robot.data.root_link_pose_w.torch.clone()
            # Five cases per group: yaw only, small tilt, excessive tilt, timeout, both.
            case = torch.arange(20, device=env.device) % 5
            angle = pose.new_tensor([2., .65, .75, 0., -.75])[case]
            pose[:, 2] += 1.
            pose[:, 3:6] = 0.
            pose[:, 4] = (angle / 2).sin()
            pose[case == 0, 5] = pose[case == 0, 4]
            pose[case == 0, 4] = 0.
            pose[:, 6] = (angle / 2).cos()
            robot.write_root_link_pose_to_sim_index(root_pose=pose)
            robot.write_root_velocity_to_sim_index(root_velocity=pose.new_zeros(20, 6))
            expired = case >= 3
            failed = (case == 2) | (case == 4)
            env.episode_length_buf[expired] = env.max_episode_length - 1
            action = pose.new_zeros(20, 31)
            _, reward, done, timeout, _ = env.step(action)
            torch.testing.assert_close(done, failed)
            torch.testing.assert_close(timeout, expired)
            torch.testing.assert_close(rm._step_reward[:, idx], -20. * failed.float())
            torch.testing.assert_close(reward, rm._step_reward.sum(1)*env.step_dt, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(env.episode_length_buf == 0, failed | expired)
            print("Yaw, tilt, timeout, simultaneous flags and reset OK, penalty per step", -20.*env.step_dt)
            _, _, done, timeout, _ = env.step(action)
            assert not (done | timeout).any() and not rm._step_reward[:, idx].any()
            print("WYS 14 rewards, 3 termination terms, no stale penalty OK")
            # Force low horizontal poses without disabling the registered tilt termination.
            pose = robot.data.root_link_pose_w.torch.clone()
            pose[:, :3] = env.scene.env_origins
            pose[:, 2] += .12
            pose[:, 3:] = pose.new_tensor([0., .70710678, 0., .70710678])
            robot.write_root_link_pose_to_sim_index(root_pose=pose)
            robot.write_root_velocity_to_sim_index(root_velocity=pose.new_zeros(20, 6))
            _, reward, done, timeout, _ = env.step(action)
            contact = rm._step_reward[:, rm.active_terms.index("undesired_contacts")]
            assert (done & (contact < 0)).any() and not timeout.any()
            torch.testing.assert_close(rm._step_reward[:, idx], -20.*done.float())
            torch.testing.assert_close(reward, rm._step_reward.sum(1)*env.step_dt, atol=1e-6, rtol=1e-5)
            print("Controlled contact and termination OK", int((done & (contact < 0)).sum()), contact.min().item())
        finally:
            raw.close()


if __name__ == "__main__":
    run(check, training=True)
