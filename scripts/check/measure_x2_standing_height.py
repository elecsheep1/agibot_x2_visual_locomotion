"""Measure root-to-lowest-ankle height on a plane, independently of the WYS reward."""
import csv
from pathlib import Path
import gymnasium as gym
import torch
from isaaclab_tasks.utils import launch_simulation
from check_wys_bootstrap import run


def measure(env):
    from isaaclab.utils.math import quat_apply
    from pxr import Usd, UsdGeom
    from x2_visual_locomotion.assets.x2_ultra_v140_cfg import X2_ULTRA_V140_USD
    env.reset()
    robot = env.scene["robot"]
    data = robot.data
    sensor = env.scene["contact_forces"]
    feet = ["left_ankle_roll_link", "right_ankle_roll_link"]
    ids = [robot.body_names.index(n) for n in feet]
    contact_ids = [sensor.body_names.index(n) for n in feet]
    stage = Usd.Stage.Open(str(X2_ULTRA_V140_USD))
    corners = []
    for name in feet:
        boxes = [p for p in stage.Traverse() if p.GetParent().GetName() == name and p.GetName().startswith("ContactProxy_")]
        assert len(boxes) == 3
        pts = []
        for box in boxes:
            xform = UsdGeom.Xformable(box).GetLocalTransformation()
            s = UsdGeom.Cube(box).GetSizeAttr().Get()/2
            pts.extend([list(xform.Transform((x,y,z))) for x in (-s,s) for y in (-s,s) for z in (-s,s)])
        corners.append(pts)
    corners = torch.tensor(corners, device=env.device, dtype=torch.float32)
    n, dt = env.num_envs, env.physics_dt
    q = data.default_joint_pos.torch.clone()
    origin = env.scene.env_origins
    pose = data.root_link_pose_w.torch.clone()
    pose[:,:3] = origin
    pose[:,3:] = pose.new_tensor([0.,0.,0.,1.])

    def place(z):
        pose[:,2] = origin[:,2] + z
        robot.write_root_link_pose_to_sim_index(root_pose=pose)
        robot.write_root_velocity_to_sim_index(root_velocity=pose.new_zeros((n,6)))
        robot.write_joint_position_to_sim_index(position=q.clone())
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
        robot.set_joint_position_target_index(target=q.clone())
        env.sim.forward()

    def step():
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(dt)

    def read():
        root = data.root_pos_w.torch[:,2] - origin[:,2]
        foot = data.body_pos_w.torch[:,ids,2] - origin[:,2:3]
        links = data.body_link_pose_w.torch[:,ids]
        rot = links[:,:,None,3:].expand(-1,-1,24,-1).reshape(-1,4)
        offsets = quat_apply(rot, corners.repeat(n,1,1).reshape(-1,3)).view(n,2,24,3)
        sole = (offsets[:,:,:,2] + links[:,:,None,2]).amin((1,2)) - origin[:,2]
        return root, foot.amin(1), sole, root-foot.amin(1)

    place(.75)
    step()  # refresh link poses while airborne
    root, low, sole, h = read()
    print("Nominal ankle IDs", ids, "joint max error", (data.joint_pos.torch-q).abs().max().item())
    assert (data.joint_pos.torch-q).abs().max() < .0001 and sole.min() > 0
    print("Nominal root-to-ankle, ankle-to-sole, root-to-sole", h.mean().item(), (low-sole).mean().item(), (root-sole).mean().item())
    print("Nominal G1 reward", torch.exp(-(.72-h).clamp_min(0).square()/.06**2).mean().item(), flush=True)
    # Start 2 mm over the plane to minimize landing impact.
    place(root-sole+.002)
    force = pose.new_zeros((n,1,3))
    force[n//2:,0,2] = data.body_mass.torch.sum(1)[n//2:]*abs(env.sim.cfg.gravity[2])*.5
    robot.permanent_wrench_composer.set_forces_and_torques_index(
        forces=force, torques=torch.zeros_like(force), body_ids=[robot.body_names.index("torso_link")],
        env_ids=torch.arange(n,device=env.device), is_global=True)
    samples = []
    for k in range(round(2/dt)):
        step()
        root, low, sole, h = read()
        forces = sensor.data.net_forces_w.torch[:,contact_ids,2]
        tilt = torch.acos((-data.projected_gravity_b.torch[:,2]).clamp(-1,1))
        samples.append(torch.stack((root,low,sole,h,forces[:,0],forces[:,1],tilt, data.root_lin_vel_w.torch[:,2]),1))
    a = torch.stack(samples)
    assert torch.isfinite(a).all()
    path = Path(__file__).resolve().parents[2]/"logs/wys_rewards/standing.csv"
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s","env","assist","root_z","lowest_ankle_z","sole_z","height","left_N","right_N","tilt_rad","vz"])
        for i,frame in enumerate(a.tolist()):
            for j,values in enumerate(frame):
                writer.writerow([(i+1)*dt,j,.5 if j>=n//2 else 0,*values])
    for group, b in enumerate(a.chunk(2,dim=1)):
        valid = (b[:,:,4:6]>1).all(2) & (b[:,:,6]<.15) & (b[:,:,7].abs()<.05)
        valid[:round(.25/dt)] = False
        print("Assist",group*.5,"valid",valid.sum().item(),"last tilt",b[-1,:,6].tolist())
        if valid.any():
            vals=b[valid]
            print("Height range",vals[:,3].min().item(),vals[:,3].max().item(),"median root/ankle/sole/h",vals[:,:4].median(0).values.tolist())
    print("Measurement OK",path)


def check(cfg,agent,args):
    """Measure X2 flat ground posture."""
    assert args.task == "X2-Velocity-Flat-v0"
    cfg.scene.num_envs=8
    import isaaclab.terrains as tg
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = tg.TerrainGeneratorCfg(
        size=(8.,8.), num_rows=1, num_cols=8, border_width=1., use_cache=False,
        sub_terrains={"flat": tg.MeshPlaneTerrainCfg(proportion=1.)},
    )
    with launch_simulation(cfg,args), torch.inference_mode():
        raw=gym.make(args.task,cfg=cfg)
        try:
            measure(raw.unwrapped)
        finally:
            raw.close()


if __name__ == "__main__":
    run(check,training=True)
