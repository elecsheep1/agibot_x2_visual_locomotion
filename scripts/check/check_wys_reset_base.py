"""Measure WYS root resets before integration and scan both soles across the training grid."""
import csv
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from check_wys_rewards import WYS_TASK, launch_simulation, mdp, run
from check_wys_full_map import clearance

POSE = {"x": (-.5,.5), "y": (-.5,.5), "yaw": (-3.14,3.14)}
VEL = {"x": (-.5,.5), "y": (-.3,.3), "z": (-.2,.2),
       "roll": (-.5,.5), "pitch": (-.5,.5), "yaw": (-.2,.2)}


def check(cfg, agent, args):
    assert args.task == WYS_TASK
    t = cfg.events.reset_base
    assert t.mode == "reset" and t.func is mdp.reset_root_state_uniform
    assert t.params["pose_range"] == POSE and t.params["velocity_range"] == VEL
    cfg.scene.num_envs = 20
    types = cfg.scene.terrain.terrain_generator.sub_terrains
    weights = np.array([v.proportion for v in types.values()])
    cols = np.searchsorted(np.cumsum(weights/weights.sum()), np.arange(20)/20+.001,side="right")
    labels = [list(types)[i] for i in cols]
    with launch_simulation(cfg, args), torch.inference_mode():
        import warp as wp
        raw = gym.make(args.task, cfg=cfg)
        try:
            env = raw.unwrapped
            robot = env.scene["robot"]
            view, data = robot.root_view, robot.data
            terrain = env.scene.terrain
            assert terrain.terrain_types.tolist() == list(range(20))
            assert terrain.terrain_origins.shape == (10,20,3)

            def read():
                return (wp.to_torch(view.get_root_transforms()).clone(),
                        wp.to_torch(view.get_root_velocities()).clone())

            limits = torch.tensor([.5,.5,3.14,.5,.3,.2,.5,.5,.2])
            def validate(ids):
                pose, vel = read()
                default = data.default_root_pose.torch
                torch.testing.assert_close(default[:,3:],pose.new_tensor([0.,0.,0.,1.]).expand(20,4))
                xyz = pose[:,:3] - env.scene.env_origins - default[:,:3]
                assert xyz[ids,2].abs().max() < 1e-5 and pose[ids,3:5].abs().max() < 1e-5
                yaw = 2*torch.atan2(pose[:,5],pose[:,6])
                yaw = torch.atan2(yaw.sin(),yaw.cos())
                sample = torch.cat([xyz[:,:2],yaw[:,None],vel-data.default_root_vel.torch],dim=-1)[ids]
                assert torch.isfinite(sample).all() and (sample.abs() <= limits+1e-5).all(), sample
                return sample

            env.reset()
            assert terrain.terrain_levels.max() <= 2
            # Observe initial landing under zero policy actions, separate from the static gap sweep.
            early = []
            for level in range(10):
                env.episode_length_buf.zero_()
                terrain.terrain_levels.fill_(level)
                terrain.env_origins[:] = terrain.terrain_origins[level,terrain.terrain_types]
                env.reset()
                assert (terrain.terrain_levels == level).all()
                for step in range(10):
                    _, reward, done, timeout, _ = env.step(torch.zeros(20,31))
                    assert torch.isfinite(reward).all() and not timeout.any()
                    assert not env.termination_manager.get_term("nan_state").any()
                    early.extend((level, int(j), step+1) for j in done.nonzero().flatten())
            print("Initial 0.2s zero-action terminations over 200 starts",len(early),early[:10])
            env.reset()
            old_pose, old_vel = read()
            env.reset(env_ids=torch.arange(0,20,2,dtype=torch.int32))
            pose, vel = read()
            torch.testing.assert_close(pose[1::2],old_pose[1::2])
            torch.testing.assert_close(vel[1::2],old_vel[1::2])
            assert (pose[::2]!=old_pose[::2]).any(1).all()
            validate(slice(None,None,2))
            env.episode_length_buf[::2] = env.max_episode_length-1
            _,r,done,timeout,_ = env.step(torch.zeros(20,31))
            assert not done.any() and torch.isfinite(r).all()
            torch.testing.assert_close(timeout,torch.arange(20)%2==0)
            validate(timeout)
            print("Partial reset and automatic timeout OK")
            env.reset()
            samples, rows = [], []
            for k in range(50):
                # Probe every level without changing the training curriculum configuration.
                level = k%10
                terrain.terrain_levels.fill_(level)
                terrain.env_origins[:] = terrain.terrain_origins[level,terrain.terrain_types]
                env.reset()
                assert (terrain.terrain_levels == level).all()
                batch = validate(slice(None))
                samples.append(batch)
                pose,_ = read()
                links = wp.to_torch(view.get_link_transforms()).reshape(20,32,7)
                torch.testing.assert_close(links[:,0,:3],pose[:,:3],atol=1e-5,rtol=0)
                torch.testing.assert_close(data.body_link_pose_w.torch,links,atol=1e-5,rtol=0)
                gaps = clearance(env, report=False)
                for j,name in enumerate(labels):
                    rows.append([k,level,j,name,*batch[j].tolist(),gaps[j].item()])
            a = torch.cat(samples)
            print("Reset min",a.amin(0).tolist())
            print("Reset max",a.amax(0).tolist())
            print("Reset mean",a.mean(0).tolist())
            assert (a.amin(0)<-.9*limits).all() and (a.amax(0)>.9*limits).all()
            assert (a.mean(0).abs()<.10*limits).all()
            assert ((a.std(0)/limits-1/3**.5).abs()<.06).all()
            path = Path("logs/wys_reset/base.csv")
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open("w",newline="") as out:
                writer = csv.writer(out)
                writer.writerow(["batch","level","column","terrain","dx","dy","yaw","vx","vy","vz","wx","wy","wz","min_sole_mm"])
                writer.writerows(rows)
            for name in types:
                g = np.array([row[-1] for row in rows if row[3]==name])
                if g.size:
                    print("Clearance",name,g.size,g.min(),g.max(),"negative",int((g<0).sum()))
                else:
                    print("Clearance",name,"no column")
            negative = sum(row[-1] < 0 for row in rows)
            if negative:
                print("WARNING negative sampled sole clearance", negative, "see", path)
            print("1000 root pose and velocity samples OK",path)
        finally:
            raw.close()


if __name__ == "__main__":
    run(check, training=True)
