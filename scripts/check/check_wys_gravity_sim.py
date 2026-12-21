"""Verify registered WYS torso assistance in PhysX, including a free-fall comparison."""
import sys
from pathlib import Path

import gymnasium as gym
import torch
from isaaclab_tasks.utils import launch_simulation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/rsl_rl"))
from runtime import run
from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import WYS_TASK


def verify(env):
    from isaaclab.utils.math import quat_apply
    from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_events import wys_apply_gravity_compensation

    env.reset()
    robot = env.scene["robot"]
    data = robot.data
    mass = data.body_mass.torch
    total = mass.sum(1)
    g = abs(env.sim.cfg.gravity[2])
    torso = robot.body_names.index("torso_link")
    composer = robot.permanent_wrench_composer
    event = env.event_manager.get_term_cfg("gravity_assist")
    assert event.func is wys_apply_gravity_compensation and event.mode == "interval"
    assert tuple(event.interval_range_s) == (0., 0.)
    assert list(event.params["asset_cfg"].body_ids) == [torso], event.params["asset_cfg"].body_ids
    assert (event.params["init_offset"], event.params["cutoff_level"]) == (.5, 4.)
    print(f"torso={torso}, mass={total.tolist()}, g={g}, half weight={float(total[0])*g*.5}")
    state = env.curriculum_manager._curriculum_state
    levels = env.scene.terrain.terrain_levels
    torch.testing.assert_close(state["terrain_levels"], levels.float().mean())
    before = levels.clone()
    env.step(total.new_zeros((4, 31)))
    env.episode_length_buf[1::2] = env.max_episode_length - 1
    _, _, terminated, timeout, extras = env.step(total.new_zeros((4, 31)))
    assert timeout.tolist() == [False, True, False, True] and not terminated.any()
    assert env.episode_length_buf.tolist() == [2, 0, 2, 0]
    assert torch.equal(before[::2], levels[::2])
    mean = levels.float().mean()
    torch.testing.assert_close(state["terrain_levels"], mean)
    alpha = (.5 - mean / 8).clamp(0., .5)
    torch.testing.assert_close(state["gravity_offset_level"], alpha.reshape(1))
    assert abs(extras["log"]["Curriculum/gravity_offset_level"] - alpha.item()) < 1e-6
    actual = quat_apply(data.body_link_pose_w.torch[:, torso, 3:], composer.out_force_b.torch[:, torso])
    expected = torch.zeros_like(actual)
    expected[:, 2] = total * g * alpha
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-5)
    print("Partial timeout OK", before.tolist(), "->", levels.tolist(), "alpha", alpha.item(), "Fz", actual[:, 2].tolist())
    env.reset()
    state["terrain_levels"] = total.new_tensor(2.)
    for _ in range(2):
        env.step(total.new_zeros((4, 31)))
        force = composer.out_force_b.torch
        assert not composer.out_torque_b.torch.any()
        assert not force[:, [i for i in range(robot.num_bodies) if i != torso]].any()
        world_ref = quat_apply(data.body_link_pose_w.torch[:, torso, 3:], force[:, torso])
        target = torch.zeros_like(world_ref)
        target[:, 2] = .25 * total * g
        torch.testing.assert_close(world_ref, target, rtol=1e-5, atol=1e-4)
    # Compare the actual torso force against world +Z.
    actual_w = quat_apply(data.body_link_pose_w.torch[:, torso, 3:], force[:, torso])
    print("Torso world-frame forces", actual_w.tolist())
    state["terrain_levels"] = total.new_tensor(4.)
    event.func(env, torch.tensor([1, 3], device=env.device), **event.params)
    force = composer.out_force_b.torch
    assert not force[1::2].any() and force[::2, torso, 2].gt(0).all()
    print("Interval, world +Z, repeated writes, cutoff and partial update OK")

    # Pitch two robots 30 degrees, with and without assistance.
    pose = data.root_link_pose_w.torch.clone()
    pose[:, 2] += 4.
    pose[:, 3:] = pose.new_tensor([0., 0., 0., 1.])
    pose[2:, 3:] = pose.new_tensor([0., .2588190451, 0., .9659258263])
    robot.write_root_link_pose_to_sim_index(root_pose=pose)
    robot.write_root_velocity_to_sim_index(root_velocity=pose.new_zeros((4, 6)))
    robot.write_joint_position_to_sim_index(position=data.default_joint_pos.torch.clone())
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(data.joint_vel.torch))
    robot.set_joint_position_target_index(target=data.default_joint_pos.torch.clone())
    env.sim.forward()
    state["terrain_levels"] = total.new_tensor(4.)
    event.func(env, None, **event.params)
    state["terrain_levels"] = total.new_tensor(0.)
    event.func(env, torch.tensor([0, 2], device=env.device), **event.params)
    dt = env.physics_dt
    for _ in range(env.cfg.decimation):
        env.scene.write_data_to_sim()
        actual = quat_apply(data.body_link_pose_w.torch[:, torso, 3:], composer.out_force_b.torch[:, torso])
        wanted = torch.zeros_like(actual)
        wanted[::2, 2] = .5 * total[::2] * g
        torch.testing.assert_close(actual, wanted, atol=1e-4, rtol=1e-5)
        print("Max horizontal force N:", actual[:, :2].abs().max().item())
        env.sim.step(render=False)
        env.scene.update(dt)
    velocity = data.body_com_vel_w.torch[..., :3]
    horizontal = (mass[..., None] * velocity[..., :2]).sum(1) / total[:, None] / (dt * env.cfg.decimation)
    torch.testing.assert_close(horizontal, torch.zeros_like(horizontal), atol=.01, rtol=0)
    vz = velocity[..., 2]
    accel = (mass * vz).sum(1) / total / (dt * env.cfg.decimation)
    print("Free-fall mean vertical acceleration:", accel.tolist())
    torch.testing.assert_close(accel, total.new_tensor([-.5, -1., -.5, -1.])*g, atol=.12, rtol=0)
    print("WYS physical gravity assistance OK")


def check(cfg, agent, args):
    """Check WYS-only external force registration in four environments."""
    assert args.task == WYS_TASK
    cfg.scene.num_envs = 4
    gen = cfg.scene.terrain.terrain_generator
    gen.num_rows, gen.num_cols = 6, 4
    # Isolate the gravity-only free-fall test. The disturbance test covers both forces.
    if hasattr(cfg.events, "constant_disturbance"):
        cfg.events.constant_disturbance = None
    disturbance = cfg.events.base_external_force_torque
    if disturbance is not None:
        assert not any(disturbance.params["force_range"] + disturbance.params["torque_range"])
    with launch_simulation(cfg, args), torch.inference_mode():
        raw = gym.make(args.task, cfg=cfg)
        try:
            verify(raw.unwrapped)
        finally:
            raw.close()


if __name__ == "__main__":
    run(check, training=True)
