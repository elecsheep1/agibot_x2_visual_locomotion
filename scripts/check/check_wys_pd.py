"""Read X2 PD gains from PhysX and compare with actuator buffers across resets."""
import csv
from pathlib import Path

import gymnasium as gym
import torch
from check_wys_rewards import WYS_TASK, launch_simulation, mdp, run

from runtime import WYS_PLAY_FOR
from check_x2_pd_profiles import EXPECTED as PROFILES

LEG = {f"{side}_{kind}_joint": gains for side in ("left", "right")
       for kind, gains in {"hip_yaw": (100.,4.), "hip_roll": (100.,4.),
                           "hip_pitch": (120.,5.), "knee": (150.,5.),
                           "ankle_pitch": (40.,2.), "ankle_roll": (40.,2.)}.items()}


EXPECTED = {
    **LEG,
    "waist_yaw_joint": (40.1792, 2.5579),
    "waist_pitch_joint": (200., 2.),
    "waist_roll_joint": (200., 2.),
    "head_pitch_joint": (2., .2),
    "head_yaw_joint": (2., .2),
}
for side in ("left", "right"):
    for joint in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow"):
        EXPECTED[f"{side}_{joint}_joint"] = (50., 3.)
    for axis in ("pitch", "roll", "yaw"):
        EXPECTED[f"{side}_wrist_{axis}_joint"] = (20., 2.)


def measure(cfg, args, baseline=False):
    assert args.task in WYS_PLAY_FOR
    original_pd = args.task != WYS_TASK
    expected = EXPECTED
    if original_pd:
        expected = {prefix + kind + "_joint": gains[:2] for kind, gains in PROFILES.items()
                    for prefix in (("",) if kind.startswith(("head_", "waist_")) else ("left_", "right_"))}
    if baseline:
        if hasattr(cfg.events, "actuator_pd_gains"):
            cfg.events.actuator_pd_gains = None
    else:
        t = cfg.events.actuator_pd_gains
        assert t.func is mdp.randomize_actuator_gains and t.mode == "startup"
        p = t.params
        assert p["operation"] == "scale" and p["distribution"] == "uniform"
        assert p["stiffness_distribution_params"] == p["damping_distribution_params"] == (.95,1.05)
        assert p["asset_cfg"].name == "robot"
    cfg.scene.num_envs = 20
    with launch_simulation(cfg, args), torch.inference_mode():
        import warp as wp
        from isaaclab.actuators import ImplicitActuator
        raw = gym.make(args.task, cfg=cfg)
        try:
            env = raw.unwrapped
            robot = env.scene["robot"]
            names = list(robot.joint_names)
            ids = [i for i,name in enumerate(names) if name in LEG]
            rest = [i for i in range(31) if i not in ids]
            assert len(ids) == 12 and len(names) == 31 and names.index("waist_yaw_joint") in rest
            view = robot.root_view

            def read():
                gains = torch.stack([wp.to_torch(view.get_dof_stiffnesses()),
                                     wp.to_torch(view.get_dof_dampings())], -1)
                assert gains.shape == (20,31,2) and torch.isfinite(gains).all()
                for actuator in robot.actuators.values():
                    assert isinstance(actuator, ImplicitActuator)
                    torch.testing.assert_close(gains[:,actuator.joint_indices],
                                               torch.stack([actuator.stiffness, actuator.damping], -1))
                return gains

            initial = read()
            reference = initial
            if not baseline:
                event = env.event_manager.get_term_cfg("actuator_pd_gains")
                assert sorted(event.params["asset_cfg"].joint_ids) == ids
                reference = torch.stack([event.func.default_joint_stiffness, event.func.default_joint_damping], -1)
                torch.testing.assert_close(initial[:,rest], reference[:,rest], atol=0, rtol=0)
                scale = initial[:,ids] / reference[:,ids]
                assert scale.min() >= .949999 and scale.max() <= 1.050001
                assert (scale.std(0)>0).all() and (scale.std(1)>0).all()
                assert not torch.allclose(scale[...,0],scale[...,1])
                print("Leg gains OK min/max",scale.amin((0,1)).tolist(),scale.amax((0,1)).tolist())
            torch.testing.assert_close(reference, reference[:1].expand_as(reference))
            assert set(names) == expected.keys()
            torch.testing.assert_close(reference[0], initial.new_tensor([expected[n] for n in names]))
            print("Verified nominal PD", args.task)
            for i in ids+[names.index("waist_yaw_joint")]:
                print("PD",i,names[i],reference[0,i].tolist(),initial[:,i].amin(0).tolist(),initial[:,i].amax(0).tolist())
            env.reset()
            torch.testing.assert_close(read(), initial)
            for step in range(4):
                if step == 2:
                    env.episode_length_buf[::2] = env.max_episode_length - 1
                a = .1*torch.sin(torch.arange(31,device=env.device)+step)
                _, r, done, timeout, _ = env.step(a.repeat(20,1))
                assert torch.isfinite(r).all() and not done.any()
                torch.testing.assert_close(timeout, (torch.arange(20,device=timeout.device)%2==0) & (step==2))
                torch.testing.assert_close(read(), initial)
            path = (Path("logs/wys_pd") / (args.task.split("-")[-2].lower() if original_pd else "")) / ("nominal.csv" if baseline else "randomized.csv")
            path.parent.mkdir(exist_ok=True,parents=True)
            with path.open("w",newline="") as out:
                writer = csv.writer(out)
                writer.writerow(["env","joint_id","name","leg","nominal_kp","nominal_kd","kp","kd"])
                for e in range(20):
                    for j,name in enumerate(names):
                        writer.writerow([e,j,name,j in ids,*reference[e,j].tolist(),*initial[e,j].tolist()])
            print("PhysX PD, 12 legs, 19 other joints, full and partial reset OK", path)
        finally:
            raw.close()


def check(cfg, agent, args):
    measure(cfg, args)


if __name__ == "__main__":
    run(check, training=True)
