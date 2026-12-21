"""Check registered WYS pushes via PhysX velocity readback and real interval scheduling."""
from unittest.mock import patch

import gymnasium as gym
import torch
from check_wys_rewards import WYS_TASK, launch_simulation, mdp, run

AXES = ("x", "y", "z", "roll", "pitch", "yaw")
BOUNDS = (.5, .5, .2, .52, .52, .78)


def check(cfg, agent, args):
    assert args.task == WYS_TASK
    term = cfg.events.push_robot
    assert term.func is mdp.push_by_setting_velocity and term.mode == "interval"
    assert tuple(term.interval_range_s) == (4., 4.) and not term.is_global_time
    assert term.params == {"velocity_range": {k: (-v,v) for k,v in zip(AXES,BOUNDS)}}
    cfg.scene.num_envs = 20
    with launch_simulation(cfg, args), torch.inference_mode():
        import warp as wp
        raw = gym.make(args.task, cfg=cfg)
        try:
            env = raw.unwrapped
            robot = env.scene["robot"]
            data, view = robot.data, robot.root_view
            composer = robot.permanent_wrench_composer
            p, t = [robot.body_names.index(n) for n in ("pelvis","torso_link")]
            manager = env.event_manager
            assert manager.active_terms["interval"].count("push_robot") == 1
            push = manager.get_term_cfg("push_robot")
            original = push.func
            limits = torch.tensor(BOUNDS, device=env.device)
            even = torch.arange(0,20,2,device=env.device)
            odd = even+1

            def read():
                return wp.to_torch(view.get_root_velocities()).clone()

            def apply(env, env_ids, **params):
                before = read()
                force = composer.out_force_b.torch.clone()
                torque = composer.out_torque_b.torch.clone()
                original(env,env_ids,**params)
                change = read()-before
                inactive = torch.ones(20,dtype=torch.bool,device=env.device)
                inactive[env_ids] = False
                assert not change[inactive].any()
                torch.testing.assert_close(composer.out_force_b.torch,force)
                torch.testing.assert_close(composer.out_torque_b.torch,torque)
                delta = change[env_ids]
                assert (delta.abs()<=limits+2e-6).all() and (delta.norm(dim=1)>0).all()
                return delta

            env.reset()
            # Nonzero input distinguishes addition from absolute velocity replacement.
            v = (limits*1.5).repeat(20,1)
            samples = []
            for i in range(100):
                robot.write_root_velocity_to_sim_index(root_velocity=v.clone())
                torch.testing.assert_close(read(), v)
                samples.append(apply(env,even if i%2 else odd,**push.params))
            x = torch.cat(samples)
            print("Push delta min", x.amin(0).tolist(), "max", x.amax(0).tolist())
            assert (x.amin(0)<-.9*limits).all() and (x.amax(0)>.9*limits).all()
            assert (x.mean(0).abs()<.1*limits).all()
            assert ((x.std(0)/limits-1/3**.5).abs()<.06).all()
            print("1000 additive pushes, isolated IDs and unchanged wrench buffers OK")

            env.reset()
            zero = torch.zeros(20,31,device=env.device)
            calls = []
            def observe(env, env_ids, **params):
                assert (composer.out_force_b.torch[:,p].norm(dim=1)>0).all()
                assert (composer.out_force_b.torch[:,t].norm(dim=1)>0).all()
                apply(env,env_ids,**params)
                calls.append((step,env_ids.tolist()))
                print("Push tick",step,step*env.step_dt,env_ids.tolist(),flush=True)

            # Hold a reproducible airborne starting state to avoid falls interrupting timers.
            # No direct timer changes; only the even environments reset after 50 steps.
            with patch.object(push,"func",observe):
                for step in range(1,456):
                    if step == 51:
                        env.reset(env_ids=even.int())
                    if (step-1)%5 == 0:
                        pose = data.default_root_pose.torch.clone()
                        pose[:,:3] += env.scene.env_origins
                        pose[:,2] += 2.
                        robot.write_root_link_pose_to_sim_index(root_pose=pose)
                        robot.write_root_velocity_to_sim_index(root_velocity=v.clone()*.2)
                        robot.write_joint_position_to_sim_index(position=data.default_joint_pos.torch.clone())
                        robot.write_joint_velocity_to_sim_index(velocity=zero.clone())
                        env.sim.forward()
                    _,reward,done,timeout,_ = env.step(zero)
                    assert torch.isfinite(reward).all() and not (done|timeout).any()
            assert len(calls)==4, calls
            period = calls[0][0]
            assert abs(period*env.step_dt-4.) <= env.step_dt+1e-6
            assert calls == [(k*period+lag,ids.tolist()) for k in (1,2) for lag,ids in ((0,odd),(50,even))]
            print("PhysX interval, partial reset and gravity/disturbance coexistence OK", period)
        finally:
            raw.close()


if __name__ == "__main__":
    run(check,training=True)
