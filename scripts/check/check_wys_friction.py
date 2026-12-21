"""Inspect X2 joint friction in PhysX with the other WYS startup events enabled."""
import csv
from pathlib import Path

import gymnasium as gym
import torch
from check_wys_pd import LEG
from check_wys_rewards import WYS_TASK, launch_simulation, mdp, run


def measure(cfg, args, baseline=False):
    assert args.task == WYS_TASK
    if baseline:
        if hasattr(cfg.events, "joint_friction"):
            cfg.events.joint_friction = None
    else:
        term = cfg.events.joint_friction
        assert term.mode == "startup" and term.func is mdp.randomize_joint_parameters
        p = term.params
        assert p["asset_cfg"].name == "robot" and p["friction_distribution_params"] == (-.05,.05)
        assert p["operation"] == "add" and p["distribution"] == "uniform"
    cfg.scene.num_envs = 20
    with launch_simulation(cfg, args), torch.inference_mode():
        import warp as wp
        raw = gym.make(args.task, cfg=cfg)
        try:
            env = raw.unwrapped
            robot = env.scene["robot"]
            view, data = robot.root_view, robot.data
            names = robot.joint_names
            legs = [i for i,n in enumerate(names) if n in LEG]
            rest = [i for i in range(31) if i not in legs]
            assert len(legs) == 12 and names.index("waist_yaw_joint") in rest

            def read():
                f = wp.to_torch(view.get_dof_friction_properties()).clone()
                assert f.shape == (20,31,3) and torch.isfinite(f).all()
                cache = torch.stack([data.joint_friction_coeff.torch, data.joint_dynamic_friction_coeff.torch,
                                     data.joint_viscous_friction_coeff.torch], -1)
                torch.testing.assert_close(f, cache)
                return f

            initial = read()
            ref = initial.new_tensor([.3,.3,0.]).expand_as(initial)
            if baseline:
                torch.testing.assert_close(initial, ref)
            else:
                t = env.event_manager.get_term_cfg("joint_friction")
                assert sorted(t.params["asset_cfg"].joint_ids) == legs
                torch.testing.assert_close(initial[:,rest], ref[:,rest])
                torch.testing.assert_close(data.joint_armature.torch, t.func.default_joint_armature)
                torch.testing.assert_close(data.joint_pos_limits.torch, t.func.default_joint_pos_limits)
                assert ((initial[:,legs]-ref[:,legs]).abs() <= .050001).all()
                assert (initial[:,legs].std(0)>0).all()
                assert (initial[:,:,1] <= initial[:,:,0]).all() and initial.min() >= 0
                assert (initial[:,legs,2] == 0).any()
            for k, col in zip(("static","dynamic","viscous"),initial[:,legs].unbind(-1)):
                print("Friction", k, col.min().item(), col.max().item(), "zeros", (col==0).sum().item())
            env.reset()
            torch.testing.assert_close(read(), initial)
            for i in range(4):
                if i == 2:
                    env.episode_length_buf[::2] = env.max_episode_length - 1
                action = .1 * torch.sin(torch.arange(31, device=env.device)+i)
                _, reward, done, timeout, _ = env.step(action.repeat(20,1))
                assert torch.isfinite(reward).all() and not done.any()
                torch.testing.assert_close(timeout, (torch.arange(20)%2==0) & (i==2))
                torch.testing.assert_close(read(), initial)
            path = Path("logs/wys_friction") / ("nominal.csv" if baseline else "randomized.csv")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w",newline="") as out:
                writer = csv.writer(out)
                writer.writerow(["env","joint_id","joint","leg","static_Nm","dynamic_Nm","viscous_Nms_per_rad"])
                for e in range(20):
                    for j,name in enumerate(names):
                        writer.writerow([e,j,name,j in legs,*initial[e,j].tolist()])
            print("PhysX friction, leg selection and resets OK", path)
        finally:
            raw.close()


def check(cfg, agent, args):
    measure(cfg, args)


if __name__ == "__main__":
    run(check, training=True)
