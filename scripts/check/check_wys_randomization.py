"""CPU checks for episode drift and deterministic, unclipped raw WYS scans."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/x2_visual_locomotion"))

from x2_visual_locomotion.utils.grid_sampling import make_patch_offsets
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys import wys_sampling as wys


def main():
    torch.manual_seed(42)
    drift = torch.zeros(4, 3)
    wys.resample_wys_drift(drift)
    assert (drift.abs() <= 0.05).all() and drift.unique(dim=0).shape[0] == 4
    before = drift.clone()
    wys.resample_wys_drift(drift, torch.tensor([1, 3]), limit=0.02)
    assert torch.equal(drift[::2], before[::2])
    assert (drift[1::2] != before[1::2]).any(dim=1).all()
    assert (drift[1::2].abs() <= 0.02).all()
    before = drift.clone()
    wys.resample_wys_drift(drift, torch.empty(0, dtype=torch.long))
    assert torch.equal(drift, before)
    print("WYS initial and partial reset OK")

    offsets = make_patch_offsets(7, device="cpu", ordering="yx")
    maps = torch.arange(693, dtype=torch.float32).reshape(1, 21, 33).repeat(4, 1, 1) / 1000
    query = torch.tensor([[[0.01, -0.01], [0.21, 0.09]]]).repeat(4, 1, 1)
    query_before = query.clone()
    points = torch.tensor([[.30, .12, -.21, -.17]]).repeat(4, 1)
    original = maps.clone(), points.clone()
    drift.zero_()
    drift[0] = torch.tensor([0.02, -0.02, 0.03])
    drift[1] = torch.tensor([-0.05, 0.05, -0.04])
    before = drift.clone()

    def scan(**kwargs):
        return wys.wys_height_scan(maps, points, query, offsets, 0.05, **kwargs).reshape(4, 2, 51)

    clean = scan()
    shifted = scan(drift=drift)
    torch.testing.assert_close(shifted[..., :2], points.reshape(4, 2, 2))
    # 0.01 + 0.02 crosses the half-cell threshold. Round AFTER applying drift.
    for e, (dx, dy, dz) in enumerate([(1, -1, 0.03), (-1, 1, -0.04), (0, 0, 0), (0, 0, 0)]):
        for k, (x, y) in enumerate([(16, 10), (20, 12)]):
            ref = maps[e, y+dy-3:y+dy+4, x+dx-3:x+dx+4] + dz
            torch.testing.assert_close(shifted[e, k, 2:], ref.T.flatten())
    assert torch.equal(clean[2:], shifted[2:])
    assert torch.equal(scan(drift=drift), shifted)
    print("WYS pre-round XY drift, shared Z drift and original coordinates OK")

    # Scan generation must leave both the caller's tensors and the RNG untouched.
    rng = torch.get_rng_state()
    assert torch.equal(clean, scan())
    assert torch.equal(shifted, scan(drift=drift))
    assert torch.equal(rng, torch.get_rng_state())
    assert torch.equal(before, drift)
    assert torch.equal(query, query_before)
    assert torch.equal(original[0], maps) and torch.equal(original[1], points)
    print("WYS deterministic raw scan, unchanged inputs and RNG OK")

    # Independently check XY-only and Z-only behavior on a non-flat grid.
    xy_only = drift.clone()
    xy_only[:, 2] = 0
    z_only = drift - xy_only
    torch.testing.assert_close(scan(drift=z_only)[..., 2:], clean[..., 2:] + drift[:, None, 2:3])
    torch.testing.assert_close(scan(drift=xy_only)[..., 2:] + drift[:, None, 2:3], shifted[..., 2:])

    maps[0].fill_(1.5)
    maps[1].fill_(-1.5)
    points[0] = torch.tensor([1.2, -1.2, -1.3, 1.3])
    raw = scan(drift=drift)
    torch.testing.assert_close(raw[..., :2], points.reshape(4, 2, 2), atol=0, rtol=0)
    torch.testing.assert_close(raw[0, :, 2:], torch.full((2, 49), 1.53))
    torch.testing.assert_close(raw[1, :, 2:], torch.full((2, 49), -1.54))
    print("WYS isolated XY/Z drift and unclipped coordinates and heights OK")


if __name__ == "__main__":
    main()
