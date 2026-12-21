"""Check local pelvis force and world-frame torso support together on PhysX."""
import gymnasium as gym
import torch
from check_wys_rewards import WYS_TASK, launch_simulation, mdp, run


def check(cfg, agent, args):
    assert args.task == WYS_TASK and cfg.events.base_external_force_torque is None
    term = cfg.events.constant_disturbance
    assert term.func is mdp.apply_external_force_torque and term.mode == "reset"
    assert term.params["force_range"] == (-7.,7.) and term.params["torque_range"] == (0.,0.)
    cfg.scene.num_envs = 20
    with launch_simulation(cfg, args), torch.inference_mode():
        from isaaclab.utils.math import quat_apply
        raw = gym.make(args.task, cfg=cfg)
        try:
            env = raw.unwrapped
            robot = env.scene["robot"]
            data = robot.data
            composer = robot.permanent_wrench_composer
            p, t = [robot.body_names.index(n) for n in ("pelvis","torso_link")]
            em = env.event_manager
            assert list(em.get_term_cfg("constant_disturbance").params["asset_cfg"].body_ids) == [p]
            assert "base_external_force_torque" not in em.active_terms["reset"]
            assist = em.get_term_cfg("gravity_assist")
            mass = data.body_mass.torch
            total = mass.sum(1)
            g = abs(env.sim.cfg.gravity[2])
            state = env.curriculum_manager._curriculum_state

            def pelvis():
                f = composer.out_force_b.torch[:,p].clone()
                assert f.abs().max() <= 7.00001 and (f.std(0)>0).all()
                return f

            def verify(f, alpha):
                actual = composer.out_force_b.torch
                torch.testing.assert_close(actual[:,p], f)
                assert not actual[:,[j for j in range(32) if j not in (p,t)]].any()
                assert not composer.out_torque_b.torch.any()
                world = quat_apply(data.body_link_pose_w.torch[:,t,3:],actual[:,t])
                expected = torch.zeros_like(world)
                expected[:,2] = alpha*total*g
                torch.testing.assert_close(world,expected,atol=1e-4,rtol=1e-5)

            env.reset()
            first = pelvis()
            print("Pelvis min/max N",first.amin(0).tolist(),first.amax(0).tolist(),flush=True)
            for i in range(6):
                if i == 5:
                    env.episode_length_buf[::2] = env.max_episode_length-1
                _, reward, done, timeout, _ = env.step(total.new_zeros(20,31))
                assert torch.isfinite(reward).all() and not done.any()
                torch.testing.assert_close(timeout, (torch.arange(20)%2==0) & (i==5))
                current = composer.out_force_b.torch[:,p].clone()
                if i == 0:
                    print("Pelvis nonzero after interval",int((current.norm(dim=1)>0).sum()),flush=True)
                torch.testing.assert_close((current!=first).any(1),timeout)
                verify(current, max(0.,.5-float(state["terrain_levels"])/8))
            env.reset()
            f = pelvis()
            assert (f!=current).any(1).all()
            for level in (0.,0.,2.,4.,4.,0.):
                state["terrain_levels"] = total.new_tensor(level)
                assist.func(env,None,**assist.params)
                verify(f,.5-level/8)
            state["terrain_levels"] = total.new_tensor(4.)
            assist.func(env,torch.arange(0,20,2),**assist.params)
            alpha = (torch.arange(20)%2)*.5
            verify(f,alpha)
            print("Pelvis persistence, partial and full resets, gravity cutoff and repeated writes OK")

            # Airborne, compare successive velocities: compare actual system momentum with external impulse.
            pose = data.root_link_pose_w.torch.clone()
            pose[:,2] += 4.
            pose[:,3:] = pose.new_tensor([0.,0.,.70710678,.70710678])
            robot.write_root_link_pose_to_sim_index(root_pose=pose)
            robot.write_root_velocity_to_sim_index(root_velocity=pose.new_zeros(20,6))
            q = data.default_joint_pos.torch.clone()
            robot.write_joint_position_to_sim_index(position=q)
            robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
            robot.set_joint_position_target_index(target=q)
            env.sim.forward()
            def advance():
                env.scene.write_data_to_sim()
                env.sim.step(render=False)
                env.scene.update(env.physics_dt)
                v = data.body_com_vel_w.torch[...,:3]
                return (mass[...,None]*v).sum(1)/total[:,None]

            # Synchronize after teleport/reset and measure delta-v, not v/dt.
            velocity = advance()
            for enabled in (True, False):
                if not enabled:
                    composer.add_forces_and_torques_index(forces=-f[:,None,:].contiguous(),
                                                         body_ids=[p], is_global=False)
                for _ in range(3):
                    q_w = data.body_link_pose_w.torch[:,p,3:].clone()
                    expected = quat_apply(q_w,f)/total[:,None] if enabled else torch.zeros_like(f)
                    expected[:,2] += (alpha-1)*g
                    new_velocity = advance()
                    acc = (new_velocity-velocity)/env.physics_dt
                    velocity = new_velocity
                    print("Airborne disturbance",enabled,"max acceleration error", (acc-expected).abs().amax(0).tolist())
                    torch.testing.assert_close(acc,expected,atol=.015,rtol=0)
            print("PhysX airborne combined force OK")
        finally:
            raw.close()


if __name__ == "__main__":
    run(check, training=True)
