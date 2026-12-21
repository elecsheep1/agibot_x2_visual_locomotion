"""CPU checks for WYS labels using fixed expected touchdown indices and X2 pose terms."""
import argparse
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from check_wys_system_pose import FEET, WYS_TASK, fixtures, load_cfg_from_registry

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "source/x2_visual_locomotion/x2_visual_locomotion/tasks/manager_based/locomotion/wys_foot_pred/labels.py"


def load_module(path):
    # Load only labels.py, without importing the training supervisor.
    spec = importlib.util.spec_from_file_location("wys_labels_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def trajectory(n, t):
    pose = torch.zeros(n, t, 27)
    pose[..., [3, 10, 17]] = 1.
    pose[..., 21:] = 999.  # Not part of the label calculation.
    return torch.zeros(n, t, 2), pose


def check_gait(m):
    contact, pose = trajectory(1, 10)
    # Original frame indices 1..9. First touchdown at 4 (left) and 2 (right).
    contact[0, 1:, 0] = torch.tensor([1, 1, 0, 1, 1, 0, 0, 1, 1])
    contact[0, 1:, 1] = torch.tensor([0, 1, 1, 0, 0, 1, 1, 0, 0])
    t = torch.arange(10, dtype=torch.float32)
    pose[0, :, 0] = t * .01
    pose[0, :, 7:9] = torch.stack([t * .1, t * .02], -1)
    pose[0, :, 14:16] = torch.stack([t * .05, -t * .03], -1)
    left = torch.tensor([4, 4, 4, 8, 8, 8, 8, 9, 9])
    right = torch.tensor([2, 6, 6, 6, 6, 9, 9, 9, 9])
    expected = torch.cat([pose[0, left, 7:9], pose[0, right, 14:16]], -1)
    expected[:, [0, 2]] -= t[1:, None] * .01
    original = pose.clone(), contact.clone()
    out = m.foothold_labels(contact, pose)
    torch.testing.assert_close(out, expected[None])
    assert torch.equal(pose, original[0]) and torch.equal(contact, original[1])
    pose[:, 0] = 111.
    contact[:, 0] = 1.
    torch.testing.assert_close(m.foothold_labels(contact, pose), out)
    print("Gait OK: support, swing, next touchdown, tail fallback, t+1 alignment")


def check_reset(m):
    contact, pose = trajectory(2, 6)
    # Same gait, only environment 0 resets between original frames 2 and 3.
    pose[0, 3:, 0] = 10.
    pose[:, :, 7] = pose[:, :, 0] + torch.arange(6) * .1
    contact[:, 4:, 0] = 1.
    resets = m.detect_resets(pose[:, :, :7])
    assert resets.nonzero().tolist() == [[0, 2]]
    out = m.foothold_labels(contact, pose)
    torch.testing.assert_close(out[:, :, 0], torch.tensor([[.2, .2, .4, .5, .5], [.4, .4, .4, .5, .5]]))
    # State at frame 2 still pairs with a label built from frame 3 in the official trainer.
    assert out.shape == (2, 5, 4)
    pose[0, 3:, :2] = torch.tensor([.3, .4])
    pose[1, 3:, :2] = torch.tensor([.4, .4])
    pose[:, 3:, 2] = 20.
    assert m.detect_resets(pose[:, :, :7]).nonzero().tolist() == [[1, 2]]
    print("Reset OK: per-env XY jump > 0.5 m, pre-jump marker, boundary fallback")


def check_x2(m):
    cfg = load_cfg_from_registry(WYS_TASK, "env_cfg_entry_point")
    group = cfg.observations.system_pose
    root, links, expected = fixtures()
    data = NS(root_link_pose_w=NS(torch=root), body_link_pose_w=NS(torch=links))
    env = NS(scene={"robot": NS(data=data)}, num_envs=len(root))
    parts = []
    for term in (group.base_pose_w, group.feet_pose_w, group.feet_pos_b):
        if "asset_cfg" in term.params:
            ref = term.params["asset_cfg"]
            assert list(ref.body_names) == FEET and ref.preserve_order
            ref.body_ids = [3, 1]
        parts.append(term.func(env, **term.params))
    pose = torch.cat(parts, -1)
    torch.testing.assert_close(pose, expected, rtol=0, atol=1e-6)
    # Two identical frames give an independently known base-frame target.
    hist = pose[:, None].repeat(1, 2, 1)
    target = m.foothold_labels(torch.ones(len(root), 2, 2), hist)
    torch.testing.assert_close(target[:, 0], expected[:, [21, 22, 24, 25]], rtol=0, atol=1e-6)
    print("X2 system_pose -> labels OK: WXYZ, 5 rotations, left/right XY, T=2")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if not args.labels.is_file():
        parser.error(f"Missing labels module: {args.labels}")
    print("Testing", args.labels)
    module = load_module(args.labels)
    check_gait(module)
    check_reset(module)
    check_x2(module)
    print("WYS foothold labels OK")
