"""CPU-only checks for WYS 27D pose observations with independent rotation fixtures."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from isaaclab.managers import ObservationTermCfg
from isaaclab.utils.string import resolve_matching_names
from isaaclab_tasks.utils import load_cfg_from_registry

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import WYS_TASK

FEET = ["left_ankle_roll_link", "right_ankle_roll_link"]


def fixtures():
    # Identity, yaw +90, roll +90, pitch +90 and a cyclic XYZ rotation.
    h = 2 ** -0.5
    q = torch.tensor([[0., 0., 0., 1.], [0., 0., h, h], [h, 0., 0., h],
                      [0., h, 0., h], [.5, .5, .5, .5]])
    xyz = torch.tensor([[10., -4., .7], [-3., 5., 1.], [6., 2., .8],
                        [1., -2., .5], [-1., 0., .9]])
    local = torch.tensor([[.3, .1, -.7], [-.2, -.15, -.65]])
    x, y, z = local.unbind(-1)
    delta = torch.stack([local, torch.stack([-y, x, z], -1), torch.stack([x, -z, y], -1),
                         torch.stack([z, y, -x], -1), torch.stack([z, x, y], -1)])
    feet = xyz[:, None] + delta
    foot_q = torch.tensor([[.1, .2, .3, .4], [-.5, .6, -.7, .8]])
    foot_q = torch.nn.functional.normalize(foot_q, dim=-1).expand(5, -1, -1)
    root = torch.cat([xyz, q], -1)
    links = torch.zeros(5, 4, 7)
    links[:, 0] = root
    links[:, [3, 1]] = torch.cat([feet, foot_q], -1)
    expected = torch.cat([xyz, q.roll(1, -1), torch.cat([feet, foot_q.roll(1, -1)], -1).flatten(1),
                          local.flatten().expand(5, -1)], -1)
    return root, links, expected


def main():
    cfg = load_cfg_from_registry(WYS_TASK, "env_cfg_entry_point")
    cfg.validate()
    groups = cfg.observations
    assert hasattr(groups, "system_pose"), "Register system_pose in X2WatchYourStepObservationsCfg"
    group = groups.system_pose
    assert group.concatenate_terms and not group.enable_corruption and not group.history_length
    terms = {k: v for k, v in vars(group).items() if isinstance(v, ObservationTermCfg)}
    assert list(terms) == ["base_pose_w", "feet_pose_w", "feet_pos_b"], list(terms)
    contact = groups.system_contact.feet_contact.params["sensor_cfg"]
    assert list(contact.body_names) == FEET and contact.preserve_order
    names = ["pelvis", FEET[1], "left_ankle_pitch_link", FEET[0]]
    data = NS()
    robot = NS(data=data, body_names=names, num_bodies=len(names),
               find_bodies=lambda keys, preserve_order: resolve_matching_names(keys, names, preserve_order=preserve_order))
    scene = {"robot": robot}
    for name, term in terms.items():
        assert term.noise is None and term.clip is None and term.scale is None
        assert not term.modifiers and not term.history_length
        if name != "base_pose_w":
            ref = term.params["asset_cfg"]
            assert ref.name == "robot" and ref.preserve_order and list(ref.body_names) == FEET
            ref.resolve(scene)
            assert list(ref.body_ids) == [3, 1]
    root, links, expected = fixtures()
    for n in (1, 5):
        env = NS(scene=scene, num_envs=n)
        data.root_link_pose_w = NS(torch=root[:n].clone())
        data.body_link_pose_w = NS(torch=links[:n].clone())
        outputs = [term.func(env, **term.params) for term in terms.values()]
        assert [v.shape for v in outputs] == [(n, 7), (n, 14), (n, 6)]
        pose = torch.cat(outputs, dim=1)
        torch.testing.assert_close(pose, expected[:n], atol=1e-6, rtol=0)
        assert torch.equal(data.root_link_pose_w.torch, root[:n])
        assert torch.equal(data.body_link_pose_w.torch, links[:n])
        print(f"system_pose [{n}, 27] OK: world XYZ + WXYZ, left/right order, base-frame XYZ")
    print("WYS system_pose CPU checks OK: identity, yaw, roll, pitch, combined rotation")


if __name__ == "__main__":
    main()
