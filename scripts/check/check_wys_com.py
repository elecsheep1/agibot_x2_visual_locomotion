"""Measure default-pose X2 CoM and isolate torso offsets from link mass variation."""
import csv
from pathlib import Path
import gymnasium as gym
import torch
from check_wys_rewards import WYS_TASK, launch_simulation, mdp, run


def torso_bounds():
    from pxr import Usd, UsdGeom, UsdPhysics
    from x2_visual_locomotion.assets.x2_ultra_v140_cfg import X2_ULTRA_V140_USD
    stage = Usd.Stage.Open(str(X2_ULTRA_V140_USD))
    torso = next(p for p in stage.Traverse() if p.GetName() == "torso_link" and p.HasAPI(UsdPhysics.RigidBodyAPI))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
    boxes = []
    for child in torso.GetChildren():
        if child.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        box = cache.ComputeRelativeBound(child, torso).ComputeAlignedRange()
        if not box.IsEmpty():
            boxes.append([list(box.GetMin()), list(box.GetMax())])
            print("Geometry", child.GetName(), boxes[-1])
    if boxes:
        b = torch.tensor(boxes)
        print("Torso local bounds", b[:,0].amin(0).tolist(), b[:,1].amax(0).tolist())


def measure(cfg, args, baseline=False):
    assert args.task == WYS_TASK
    if baseline:
        cfg.events.base_com = None
    else:
        t = cfg.events.base_com
        assert t is not None, "Missing WYSEventsCfg.base_com. Check for duplicate add_base_mass definitions."
        assert t.mode == "startup" and t.func is mdp.randomize_rigid_body_com
        assert t.params["asset_cfg"].name == "robot" and t.params["asset_cfg"].body_names == "torso_link"
        assert t.params["com_range"] == {k: (-.05,.05) for k in "xyz"}
    cfg.scene.num_envs = 20
    # Isolate CoM and mass effects at the common nominal pose.
    if baseline and hasattr(cfg.events, "default_joint_pos_offset"):
        cfg.events.default_joint_pos_offset = None
    with launch_simulation(cfg, args), torch.inference_mode():
        import warp as wp
        from isaaclab.utils.math import quat_apply, quat_apply_inverse
        raw = gym.make(args.task, cfg=cfg)
        try:
            env = raw.unwrapped
            robot = env.scene["robot"]
            data = robot.data
            idx = robot.body_names.index("torso_link")
            def read():
                return wp.to_torch(robot.root_view.get_coms()).clone().reshape(20,32,7)
            local = read()
            assert torch.isfinite(local).all()
            nominal = local if baseline else env.event_manager.get_term_cfg("base_com").func.default_com
            torch.testing.assert_close(nominal, nominal[:1].expand_as(nominal))
            torch.testing.assert_close(local, data.body_com_pose_b.torch)
            delta = local[:,idx,:3] - nominal[:,idx,:3]
            expected = nominal.clone()
            expected[:,idx,:3] += delta
            torch.testing.assert_close(local, expected)
            assert delta.abs().max() <= .050001
            if not baseline:
                assert (delta.std(0) > 0).all()
            print("Torso ID, nominal local m", idx, nominal[0,idx,:3].tolist())
            print("Offset min/max m", delta.amin(0).tolist(), delta.amax(0).tolist())
            torso_bounds()
            view = robot.root_view
            def properties():
                return tuple(wp.to_torch(getter()).clone() for getter in (
                    view.get_material_properties, view.get_masses, view.get_inertias,
                    view.get_dof_stiffnesses, view.get_dof_dampings, view.get_dof_friction_properties))
            initial = properties()
            materials, mass, inertia, stiffness, damping, friction = initial
            from check_wys_pd import LEG
            legs = [i for i, n in enumerate(robot.joint_names) if n in LEG]
            rest = [i for i in range(31) if i not in legs]
            pd = env.event_manager.get_term_cfg("actuator_pd_gains")
            assert len(legs) == 12 and sorted(pd.params["asset_cfg"].joint_ids) == legs
            for gains, reference in ((stiffness, pd.func.default_joint_stiffness),
                                     (damping, pd.func.default_joint_damping)):
                scale = gains[:, legs] / reference[:, legs]
                assert .949999 <= scale.min() < scale.max() <= 1.050001 and (scale.std(0)>0).all()
                torch.testing.assert_close(gains[:, rest], reference[:, rest], atol=0, rtol=0)
            fr = env.event_manager.get_term_cfg("joint_friction")
            assert sorted(fr.params["asset_cfg"].joint_ids) == legs
            base = torch.stack([fr.func.default_joint_friction_coeff, fr.func.default_dynamic_joint_friction_coeff,
                                fr.func.default_viscous_joint_friction_coeff], dim=-1)
            torch.testing.assert_close(friction[:,rest], base[:,rest], atol=0, rtol=0)
            assert (friction[:,legs]-base[:,legs]).abs().max() <= .050001
            assert (friction[:,legs].std(0)>0).all() and friction.min()>=0
            assert (friction[...,1]<=friction[...,0]).all()
            print("PD and friction active in combined simulation OK")
            assert (materials[..., 1] <= materials[..., 0]).all()
            assert 1 < materials.reshape(-1, 3).unique(dim=0).size(0) <= 64
            for col, (lo, hi) in zip(materials.unbind(-1), ((.3,1.6),(.3,1.2),(0.,.5))):
                assert lo <= col.min() < col.max() <= hi
            event = env.event_manager.get_term_cfg("add_base_mass").func
            ratio = mass / event.default_mass
            assert .799999 <= ratio.min() < ratio.max() <= 1.200001
            torch.testing.assert_close(inertia, event.default_inertia * ratio[..., None], atol=1e-7, rtol=1e-4)
            default = data.default_joint_pos.torch.clone()
            action = env.action_manager.get_term("joint_pos")
            env.action_manager.process_action(torch.zeros_like(default))
            q = action.processed_actions.clone()
            torch.testing.assert_close(q, q[:1].expand_as(q))
            if getattr(cfg.events, "default_joint_pos_offset", None) is not None:
                offsets = default - q
                assert offsets.abs().max() <= .010001 and (offsets.std(0) > 0).all()
                print("Joint offsets alongside material, mass and CoM OK", offsets.shape)
            env.reset()
            pelvis = robot.body_names.index("pelvis")
            composer = robot.permanent_wrench_composer
            def disturbance():
                f = composer.out_force_b.torch[:,pelvis].clone()
                assert f.abs().max() <= 7.00001 and (f.norm(dim=1)>0).all()
                assert not composer.out_torque_b.torch[:,pelvis].any()
                return f
            before = disturbance()
            torch.testing.assert_close(data.default_joint_pos.torch, default)
            torch.testing.assert_close(properties(), initial)
            torch.testing.assert_close(read(), local)
            env.episode_length_buf[::2] = env.max_episode_length - 1
            _, rew, done, timeout, _ = env.step(local.new_zeros(20,31))
            torch.testing.assert_close(data.default_joint_pos.torch, default)
            assert torch.isfinite(rew).all() and not done.any()
            torch.testing.assert_close(timeout, torch.arange(20)%2 == 0)
            torch.testing.assert_close(read(), local)
            torch.testing.assert_close(properties(), initial)
            torch.testing.assert_close((disturbance()!=before).any(1), timeout)
            print("Seven randomizations, partial reset and pelvis force OK")
            world = quat_apply(data.body_link_pose_w.torch[:, idx, 3:],
                               robot.permanent_wrench_composer.out_force_b.torch[:, idx])
            level = float(env.curriculum_manager._curriculum_state["terrain_levels"])
            alpha = max(0., min(.5, .5-level/8))
            assert alpha > 0
            target = torch.zeros_like(world)
            target[:, 2] = alpha * mass.sum(1) * abs(env.sim.cfg.gravity[2])
            torch.testing.assert_close(world, target, atol=1e-4, rtol=1e-5)
            print("Combined material, mass, inertia and gravity OK", alpha)
            # Refresh kinematics in free space without ground contacts or gravity assistance.
            robot.permanent_wrench_composer.reset()
            pose = data.root_link_pose_w.torch.clone()
            pose[:,:3] = env.scene.env_origins
            pose[:,2] += 2.
            pose[:,3:] = pose.new_tensor([0.,0.,0.,1.])
            # Use the nominal zero-action target for identical pose across all robots.
            robot.write_root_link_pose_to_sim_index(root_pose=pose)
            robot.write_root_velocity_to_sim_index(root_velocity=pose.new_zeros(20,6))
            robot.write_joint_position_to_sim_index(position=q.clone())
            robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
            robot.set_joint_position_target_index(target=q.clone())
            env.sim.forward()
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            env.scene.update(env.physics_dt)
            error = (data.joint_pos.torch-q).abs().max()
            print("Pose max error", error.item())
            assert error < 1e-4
            links = data.body_link_pose_w.torch
            root = data.root_link_pose_w.torch
            masses = data.body_mass.torch
            default = env.event_manager.get_term_cfg("add_base_mass").func.default_mass
            def center(com, m):
                w = links[:,:,:3] + quat_apply(links[:,:,3:], com[:,:,:3])
                return quat_apply_inverse(root[:,3:], ((w-root[:,None,:3])*m[...,None]).sum(1)/m.sum(1,keepdim=True))
            ref = center(nominal, default)
            before = center(nominal, masses)
            after = center(local, masses)
            expected_shift = quat_apply_inverse(root[:,3:], quat_apply(links[:,idx,3:],delta)) * (masses[:,idx]/masses.sum(1))[:,None]
            torch.testing.assert_close(after-before, expected_shift, atol=3e-6, rtol=1e-4)
            torch.testing.assert_close(ref, ref[:1].expand_as(ref), atol=1e-5, rtol=0)
            print("Pelvis frame nominal m", ref.mean(0).tolist())
            print("Whole body shift mm min/max norm", *((after-before).norm(dim=1)*1000).aminmax())
            path = Path("logs/wys_mass") / ("com_nominal.csv" if baseline else "com_randomized.csv")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="") as out:
                writer = csv.writer(out)
                writer.writerow(["env"] + [f"{k}_{axis}_m" for k in ("torso_local","offset_local","nominal_base","mass_only_base","actual_base","shift_base") for axis in "xyz"])
                for i,row in enumerate(torch.cat([local[:,idx,:3],delta,ref,before,after,after-before],1).tolist()):
                    writer.writerow([i,*row])
            print("CoM isolation, full and partial resets OK", path)
        finally:
            raw.close()


def check(cfg, agent, args):
    measure(cfg, args)


if __name__ == "__main__":
    run(check, training=True)
