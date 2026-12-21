"""Run all 20 terrain columns, reset probes, real PPO and TensorBoard on CPU PhysX."""
import re
import torch
from check_wys_bootstrap import check, run, check_obs
from check_wys_gravity_logging import verify_logs


def clearance(env, *, report=True):
    from isaaclab.utils.math import quat_apply
    from isaaclab.utils.warp.ops import raycast_mesh
    from x2_visual_locomotion.assets.x2_ultra_v140_cfg import X2_ULTRA_V140_USD
    robot, scanner = env.scene["robot"], env.scene["height_scanner"]
    mesh = scanner.meshes[(scanner.cfg.mesh_prim_paths[0], scanner._device)]
    boxes = re.findall(r'def Cube "ContactProxy_\d+".*?xformOp:scale = \((.*?)\).*?xformOp:translate = \((.*?)\)',
                       X2_ULTRA_V140_USD.read_text(), re.S)
    grid = torch.cartesian_prod(torch.linspace(-1, 1, 5), torch.linspace(-1, 1, 7), torch.tensor([-1.]))
    points = []
    for i, side in enumerate(("left", "right")):
        pose = robot.data.body_link_pose_w.torch[:, robot.body_names.index(side+"_ankle_roll_link")]
        for scale, center in boxes[i*3:i*3+3]:
            local = grid * torch.tensor(list(map(float, scale.split(",")))) + torch.tensor(list(map(float, center.split(","))))
            points.append(quat_apply(pose[:, None, 3:].expand(-1,len(grid),-1).reshape(-1,4),
                                     local.repeat(env.num_envs,1)).reshape(env.num_envs,-1,3)+pose[:,None,:3])
    assert len(points) == 6
    soles = torch.cat(points, 1)
    starts = soles.clone()
    starts[:,:,2] += 2.
    dirs = torch.zeros_like(starts)
    dirs[:,:,2] = -1
    hits = raycast_mesh(starts, dirs, mesh)[0]
    assert torch.isfinite(hits).all()
    gaps = (soles[:,:,2]-hits[:,:,2]).amin(1)*1000
    if report:
        print("Reset sole min mm per column", gaps.round(decimals=2).tolist(), flush=True)
    return gaps


def probe(env):
    from isaaclab.utils.math import quat_apply
    from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_observations import wys_elevation_map
    terrain = env.scene.terrain
    levels = terrain.terrain_levels
    robot = env.scene["robot"]
    assert terrain.terrain_origins.shape == (10,20,3)
    assert terrain.terrain_types.tolist() == list(range(20))
    assert levels.min() >= 0 and levels.max() <= 2
    print("Initial levels", levels.tolist())
    print("Before first reset XY distances", (robot.data.root_pos_w.torch[:,:2]-env.scene.env_origins[:,:2]).norm(dim=1).tolist())
    obs, _ = env.reset()
    print("First reset levels", levels.tolist(), flush=True)
    clearance(env)
    for step in range(4):
        check_obs(obs, env)
        sensor = env.scene["height_scanner"]
        hits = sensor.data.ray_hits_w.torch
        assert hits.shape == (20,693,3) and torch.isfinite(hits).all()
        target = sensor.data.pos_w.torch[:,2:3] - hits[:,:,2] - .5
        torch.testing.assert_close(wys_elevation_map(env).flatten(1), target)
        torch.testing.assert_close(obs["critic"][:,105:798], target.clamp(-1,1))
        torch.testing.assert_close(env.scene.env_origins, terrain.terrain_origins[levels, terrain.terrain_types])
        obs, _, _, _, _ = env.step(torch.zeros(20,31))
    print("20 columns, 693 rays, map and 102D scans OK", flush=True)
    # Force two controlled timeout conditions, not a learned walking test.
    ids = torch.tensor([0,1])
    levels[ids] = 2
    terrain.env_origins[ids] = terrain.terrain_origins[levels[ids], terrain.terrain_types[ids]]
    pose = robot.data.root_link_pose_w.torch.clone()
    pose[:2,:3] = terrain.env_origins[:2]
    pose[:2,2] += 2.
    pose[0,0] += 4.5
    robot.write_root_link_pose_to_sim_index(root_pose=pose)
    env.command_manager.get_command("base_velocity")[:2,0] = 1.
    env.episode_length_buf[:2] = env.max_episode_length - 1
    _, _, _, timeout, extras = env.step(torch.zeros(20,31))
    print("Controlled reset levels", levels.tolist(), flush=True)
    assert timeout[:2].all() and levels[:2].tolist() == [3,1]
    alpha = (.5-levels.float().mean()/8).clamp(0,.5)
    assert abs(extras["log"]["Curriculum/gravity_offset_level"] - alpha.item()) < 1e-6
    idx = robot.body_names.index("torso_link")
    force = quat_apply(robot.data.body_link_pose_w.torch[:,idx,3:], robot.permanent_wrench_composer.out_force_b.torch[:,idx])
    target = torch.zeros_like(force)
    target[:,2] = robot.data.body_mass.torch.sum(1)*abs(env.sim.cfg.gravity[2])*alpha
    torch.testing.assert_close(force,target,atol=1e-4,rtol=1e-5)
    print("Promotion/demotion and gravity OK", alpha.item(), force[0].tolist(),flush=True)


def verify(cfg, agent, args):
    assert (cfg.scene.terrain.terrain_generator.num_rows,cfg.scene.terrain.terrain_generator.num_cols)==(10,20)
    check(cfg, agent, args, verify_logs=verify_logs, full_map_check=probe)


if __name__ == "__main__":
    run(verify, training=True)
