"""Validate official WYS joint reset semantics on the registered X2 PhysX model."""
import gymnasium as gym
import torch
from check_wys_rewards import WYS_TASK, launch_simulation, mdp, run


def check(cfg, agent, args):
    assert args.task == WYS_TASK
    term = cfg.events.reset_robot_joints
    assert term.mode == "reset" and term.func is mdp.reset_joints_by_scale
    assert term.params == {"position_range": (1.,1.), "velocity_range": (-1.,1.)}
    cfg.scene.num_envs = 20
    with launch_simulation(cfg, args), torch.inference_mode():
        import warp as wp
        raw = gym.make(args.task, cfg=cfg)
        try:
            env = raw.unwrapped
            robot = env.scene["robot"]
            data, view = robot.data, robot.root_view
            assert env.event_manager.active_terms["reset"].count("reset_robot_joints") == 1
            q0 = data.default_joint_pos.torch.clone()
            v0 = data.default_joint_vel.torch.clone()
            assert q0.shape == (20,31) and not v0.any()
            assert (q0.std(0)>0).all()
            limits = data.soft_joint_pos_limits.torch
            assert (q0 >= limits[...,0]).all() and (q0 <= limits[...,1]).all()

            def read():
                return (wp.to_torch(view.get_dof_positions()).clone(),
                        wp.to_torch(view.get_dof_velocities()).clone())

            def verify(mask):
                q,v = read()
                torch.testing.assert_close(q[mask], q0[mask], atol=1e-6, rtol=0)
                torch.testing.assert_close(v[mask], v0[mask], atol=1e-6, rtol=0)
                torch.testing.assert_close(data.default_joint_pos.torch, q0)
                print("Joint reset OK", int(mask.sum()), "max |q-q0|", (q[mask]-q0[mask]).abs().max().item(),
                      "max |velocity|", v[mask].abs().max().item())

            all_envs = torch.ones(20, dtype=torch.bool)
            even = torch.arange(20)%2 == 0
            for _ in range(3):
                env.reset()
                verify(all_envs)
            action = torch.linspace(-.3,.3,31).repeat(20,1)
            _,r,done,timeout,_ = env.step(action)
            assert torch.isfinite(r).all() and not (done|timeout).any()
            before = read()
            assert (before[1][even].abs().amax(1)>.001).all()
            env.reset(env_ids=even.nonzero().flatten().int())
            verify(even)
            for old,new in zip(before,read()):
                torch.testing.assert_close(new[~even],old[~even])
            env.episode_length_buf[~even] = env.max_episode_length-1
            obs,r,done,timeout,_ = env.step(action)
            assert torch.isfinite(r).all() and not done.any()
            torch.testing.assert_close(timeout,~even)
            verify(~even)
            for key in ("critic","system_state"):
                torch.testing.assert_close(obs[key][~even,12:74],torch.zeros(10,62),atol=1e-6,rtol=0)
            print("Full, selected and timeout joint resets, clean relative observations OK")
        finally:
            raw.close()


if __name__ == "__main__":
    run(check, training=True)
