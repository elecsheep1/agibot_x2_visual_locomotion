"""Offline WYS deterministic playback. Capture physics substeps before auto-reset."""
import os
import re
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rsl_rl"))
import play
from runtime import run, WYS_PLAY_FOR, WYS_PLAY_TASK


# Active joints from x2_pace_fullbody_data_20261211 train and validation manifests.
# Do not use holding gains from inactive joints.
WALK_PD = {
    "head_pitch_joint": (10.0, 0.8),
    "head_yaw_joint": (3.4, 0.114),
    "left_ankle_pitch_joint": (40.0, 2.0),
    "left_ankle_roll_joint": (40.0, 2.0),
    "left_elbow_joint": (50.0, 3.0),
    "left_hip_pitch_joint": (120.0, 5.0),
    "left_hip_roll_joint": (100.0, 4.0),
    "left_hip_yaw_joint": (100.0, 4.0),
    "left_knee_joint": (150.0, 5.0),
    "left_shoulder_pitch_joint": (50.0, 3.0),
    "left_shoulder_roll_joint": (50.0, 3.0),
    "left_shoulder_yaw_joint": (50.0, 3.0),
    "left_wrist_pitch_joint": (20.0, 2.0),
    "left_wrist_roll_joint": (20.0, 2.0),
    "left_wrist_yaw_joint": (20.0, 2.0),
    "right_ankle_pitch_joint": (40.0, 2.0),
    "right_ankle_roll_joint": (40.0, 2.0),
    "right_elbow_joint": (50.0, 3.0),
    "right_hip_pitch_joint": (120.0, 5.0),
    "right_hip_roll_joint": (100.0, 4.0),
    "right_hip_yaw_joint": (100.0, 4.0),
    "right_knee_joint": (150.0, 5.0),
    "right_shoulder_pitch_joint": (50.0, 3.0),
    "right_shoulder_roll_joint": (50.0, 3.0),
    "right_shoulder_yaw_joint": (50.0, 3.0),
    "right_wrist_pitch_joint": (20.0, 2.0),
    "right_wrist_roll_joint": (20.0, 2.0),
    "right_wrist_yaw_joint": (20.0, 2.0),
    "waist_pitch_joint": (200.0, 2.0),
    "waist_roll_joint": (200.0, 2.0),
    "waist_yaw_joint": (40.1792, 2.5579),
}


def set_pd(cfg, profile):
    assert profile in ("walk29", "full", "legs", "ankles", "baseline")
    expected = {}
    for actuator in cfg.scene.robot.actuators.values():
        names = [k for k in WALK_PD if any(re.fullmatch(p, k) for p in actuator.joint_names_expr)]
        assert names and not set(names).intersection(expected)
        for k in names:
            if "_ankle_" in k:
                original = (40., 3.) if "pitch" in k else (30., 3.)
            elif "_hip_" in k or "_knee_" in k or k == "waist_yaw_joint":
                original = (80., 4.5)
            else:
                if k.startswith("waist_"):
                    original = (60., 4.5)
                elif k.startswith("head_"):
                    original = (2., .2)
                elif "_shoulder_pitch_" in k or "_shoulder_roll_" in k:
                    original = (30., 1.5)
                elif "_wrist_pitch_" in k or "_wrist_roll_" in k:
                    original = (5., .45)
                else:
                    original = (20., 1.5)
            # The two PACE head hold gains are not part of LOCOMOTION_DEFAULT.
            use = (
                profile == "full"
                or (profile == "walk29" and not k.startswith("head_"))
                or (profile in ("legs", "ankles") and "_ankle_" in k)
                or (profile == "legs" and ("_hip_" in k or "_knee_" in k))
            )
            expected[k] = WALK_PD[k] if use else original
        actuator.stiffness = {k: expected[k][0] for k in names}
        actuator.damping = {k: expected[k][1] for k in names}
    assert expected.keys() == WALK_PD.keys()
    return expected


def check(cfg, agent, args):
    assert args.task in WYS_PLAY_FOR.values() and cfg.wys_resume_model
    assert args.num_envs % 6 == 0 and args.steps >= 250
    profile = os.getenv("WYS_PD", "")
    expected = set_pd(cfg, profile) if profile else None
    g = cfg.scene.terrain.terrain_generator
    g.num_cols, g.num_rows, g.seed = 6, 1, args.seed
    g.difficulty_range = (0.25, 0.25)
    g.sub_terrains = {k: g.sub_terrains[k] for k in ("flat", "pyramid_stairs", "pyramid_stairs_inv")}
    for t, p in zip(g.sub_terrains.values(), (4., 1., 1.)):
        t.proportion = p
    lateral = os.getenv("WYS_LATERAL") == "1"
    if lateral:
        g.sub_terrains = {"flat": g.sub_terrains["flat"]}
    cfg.curriculum.terrain_levels = None
    cfg.events.reset_base.params.update(pose_range={}, velocity_range={})
    cfg.events.reset_robot_joints.params["velocity_range"] = (0., 0.)
    step = play.RslRlVecEnvWrapper.step
    frames, dones, contacts = [], [], []
    motion = []
    commands = [(0,0,0),(.55,0,0),(0,.3,0),(0,0,.8),(.55,0,0),(.55,0,0)]
    print("FPM", cfg.wys_resume_model)

    if lateral:
        commands = [(0., v, 0.) for v in (-.5, -.3, -.2, .2, .3, .5)]

    def capture(env, actions):
        base = env.unwrapped
        robot = base.scene["robot"]
        term = base.command_manager.get_term("base_velocity")
        cols = base.scene.terrain.terrain_types
        if not frames:
            if expected:
                import warp as wp
                view = robot.root_view
                actual = torch.stack([wp.to_torch(view.get_dof_stiffnesses()),
                                      wp.to_torch(view.get_dof_dampings())], -1)
                ref = actual.new_tensor([expected[k] for k in robot.joint_names])
                torch.testing.assert_close(actual, ref.expand_as(actual))
                print("Verified PD", profile, actual.shape)
            print("columns", cols, "origins", base.scene.env_origins[::args.num_envs//6])
            term.is_standing_env.zero_()
            term.is_turning_env.zero_()
            term.vel_command_b.zero_()
        if len(dones) == (49 if lateral else 0):
            term.vel_command_b[:] = torch.tensor(commands, device=base.device)[cols]
        update = base.scene.update

        def record(*a, **kw):
            update(*a, **kw)
            data = robot.data
            frames.append(torch.stack([getattr(data, k).torch for k in
                          ("joint_pos", "joint_pos_target", "joint_vel", "applied_torque")]).cpu().clone())

        with patch.object(base.scene, "update", record):
            result = step(env, actions)
        obs, _, done, _ = result
        motion.append(torch.cat([robot.data.root_lin_vel_b.torch, robot.data.root_ang_vel_b.torch,
                                 robot.data.root_pos_w.torch, term.vel_command_b], dim=1).cpu().clone())
        dones.append(done.cpu().clone())
        contacts.append(obs["system_contact"].cpu().clone())
        if len(dones) == args.steps:
            assert len(frames) == args.steps * cfg.decimation
            assert torch.allclose(term.vel_command_b[~torch.stack(dones).bool().any(0)],
                                  torch.tensor(commands, device=base.device)[cols][~torch.stack(dones).bool().any(0)])
            label = profile or ("v3" if args.task == WYS_PLAY_TASK else "v4")
            out = args.checkpoint.with_suffix(f".{label}" + (".side.npz" if lateral else ".joints.npz"))
            np.savez_compressed(out, motion=torch.stack(motion).numpy(), data=torch.stack(frames).numpy(), done=torch.stack(dones).numpy(),
                                contact=torch.stack(contacts).numpy(), names=robot.joint_names,
                                cols=cols.cpu().numpy(), dt=cfg.sim.dt, decimation=cfg.decimation)
            print("Saved", out)
        return result

    with patch.object(play.RslRlVecEnvWrapper, "step", capture):
        play.play(cfg, agent, args)


if __name__ == "__main__":
    run(check, training=False)
