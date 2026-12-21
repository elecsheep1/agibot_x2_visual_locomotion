"""Infer X2 sagittal mirror signs from USD joint frames and PhysX link poses."""
import csv
import sys
from pathlib import Path

import gymnasium as gym
import torch
from isaaclab_tasks.utils import launch_simulation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/rsl_rl"))
from runtime import run


def opposite(name):
    for side, other in (("left_", "right_"), ("right_", "left_")):
        if name.startswith(side):
            return other + name[len(side):]
    return name


def check(cfg, agent, args):
    """Compare both sides of each hinge at symmetric default joint positions."""
    cfg.scene.num_envs = 4
    # Geometry and nominal action checks require the unperturbed reference pose.
    if hasattr(cfg.events, "default_joint_pos_offset"):
        cfg.events.default_joint_pos_offset = None
    cfg.events.reset_robot_joints.params["position_range"] = (1., 1.)
    terrain = cfg.scene.terrain.terrain_generator
    if terrain is not None:
        terrain.num_rows, terrain.num_cols = 2, 4
    with launch_simulation(cfg, args), torch.inference_mode():
        from pxr import Gf, Usd, UsdPhysics
        from isaaclab.utils.math import quat_apply, quat_apply_inverse

        raw = gym.make(args.task, cfg=cfg)
        try:
            env = raw.unwrapped
            env.reset()
            robot = env.scene["robot"]
            data = robot.data
            names = list(env.action_manager.get_term("joint_pos")._joint_names)
            assert len(set(names)) == 31 and names == list(robot.joint_names)
            q0 = data.default_joint_pos.torch
            torch.testing.assert_close(data.joint_pos.torch, q0, atol=1e-5, rtol=0)
            stage = Usd.Stage.Open(str(cfg.scene.robot.spawn.usd_path))
            joints = {p.GetName(): UsdPhysics.RevoluteJoint(p) for p in stage.Traverse()
                      if p.IsA(UsdPhysics.RevoluteJoint)}
            assert set(joints) == set(names)
            pose = data.body_link_pose_w.torch
            root = data.root_link_pose_w.torch[:, None, 3:].expand(-1, 31, -1)
            labels = [joints[n].GetAxisAttr().Get() for n in names]

            def axes(side):
                ids, vectors = [], []
                for name, label in zip(names, labels):
                    joint = joints[name]
                    body, = getattr(joint, f"GetBody{side}Rel")().GetTargets()
                    ids.append(robot.body_names.index(body.name))
                    rot = getattr(joint, f"GetLocalRot{side}Attr")().Get()
                    vectors.append(list(rot.Transform(Gf.Vec3f.Axis("XYZ".index(label)))))
                local = pose.new_tensor(vectors).expand(pose.shape[0], -1, -1)
                return quat_apply_inverse(root, quat_apply(pose[:, ids, 3:], local))

            a, child = axes(0), axes(1)
            print("hinge error max", (a-child).abs().max().item())
            torch.testing.assert_close(a, child, atol=1e-4, rtol=0)
            perm = [names.index(opposite(n)) for n in names]
            assert [perm[i] for i in perm] == list(range(31))
            assert sum(i == j for i, j in enumerate(perm)) == 5
            reflected = a * a.new_tensor([-1., 1., -1.])
            signs = (reflected * a[:, perm]).sum(-1).sign()
            assert signs.abs().eq(1).all() and signs.eq(signs[0]).all()
            error = (reflected - signs[..., None] * a[:, perm]).abs().amax(dim=(0, 2))
            print("axis mirror error max", error.max().item())
            assert error.max() < 1e-4
            assert torch.equal(signs, signs[:, perm])
            torch.testing.assert_close(q0[:, perm] * signs, q0)
            probe = torch.arange(1, 32, device=q0.device).expand_as(q0).float()
            torch.testing.assert_close((probe[:, perm] * signs)[:, perm] * signs, probe)
            path = ROOT / "logs/x2_symmetry/axes.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["index", "joint", "mirror_index", "sign", "usd_axis",
                                 "pelvis_x", "pelvis_y", "pelvis_z", "max_abs_error"])
                for i, name in enumerate(names):
                    writer.writerow([i, name, perm[i], int(signs[0, i]), labels[i],
                                     *a[0, i].tolist(), error[i].item()])
            print("X2 axes OK", path)
        finally:
            raw.close()


if __name__ == "__main__":
    run(check, training=True)
