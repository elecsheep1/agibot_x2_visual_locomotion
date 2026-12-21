"""Check WYS scan reflection using index and terrain-resampling references."""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_observations import get_wys_patch_offsets
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_sampling import wys_height_scan


def reference(x):
    out = torch.empty_like(x)
    for dst, src in ((0, 51), (51, 0)):
        out[..., dst] = x[..., src]
        out[..., dst+1] = -x[..., src+1]
        for i in range(49):
            row, col = divmod(i, 7)
            out[..., dst+2+i] = x[..., src+2+7*row+6-col]
    return out


def check_sampling(mirror, device, height_mirror=None):
    offsets = get_wys_patch_offsets(SimpleNamespace(device=device))
    terrain = torch.arange(2*21*33, device=device, dtype=torch.float32).reshape(2, 21, 33)
    pred = terrain.new_tensor([[.13, .17, -.21, -.08], [.32, .24, -.4, -.2]])
    query = terrain.new_tensor([[[.1, .15], [-.2, -.1]], [[.8, .5], [-.8, -.5]]])
    xy = terrain.new_tensor([1., -1.])
    other_pred = (pred.reshape(2, 2, 2)[:, [1, 0]] * xy).flatten(1)
    other_query = query[:, [1, 0]] * xy
    reflected = terrain.flip(1) if height_mirror is None else height_mirror(
        terrain.flatten(1)).reshape_as(terrain)
    for z in (0., .031):
        drift = terrain.new_tensor([[.04, -.03, z], [.03, .04, -z]])
        scan = wys_height_scan(terrain, pred, query, offsets, .05, drift=drift)
        expected = wys_height_scan(reflected, other_pred, other_query, offsets, .05,
                                   drift=drift * terrain.new_tensor([1., -1., 1.]))
        torch.testing.assert_close(mirror(scan), expected, atol=0, rtol=0)
    print(f"{device}: asymmetric terrain, edge clamping, independent XY queries and drift OK")


def check_mirror(mirror, device):
    for dtype in (torch.float32, torch.float64):
        for shape in ((102,), (0, 102), (4096, 102), (24, 4, 102)):
            x = torch.arange(torch.Size(shape).numel()*2, device=device, dtype=dtype)
            x = x.reshape(*shape[:-1], 204)[..., ::2]
            saved = x.clone()
            y = mirror(x)
            torch.testing.assert_close(y, reference(saved), rtol=0, atol=0)
            assert torch.equal(x, saved)
            torch.testing.assert_close(mirror(y), saved, rtol=0, atol=0)
    for shape in ((), (101,), (2, 103), (4, 207), (4, 900)):
        try:
            mirror(torch.zeros(shape, device=device))
        except ValueError:
            continue
        raise AssertionError(f"Expected ValueError for {shape}")
    print(f"{device}: 102D scan mirror, input preservation, double mirror and invalid widths OK")


def check_height(fn, foot_mirror, device):
    from isaaclab_tasks.utils import load_cfg_from_registry
    from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import WYS_TASK

    cfg = load_cfg_from_registry(WYS_TASK, "env_cfg_entry_point")
    scanner = cfg.observations.critic.height_scan.params["sensor_cfg"].name
    pattern = getattr(cfg.scene, scanner).pattern_cfg
    starts, _ = pattern.func(pattern, device="cpu")
    assert pattern.ordering == "xy" and starts.shape == (693, 3)
    # Match (x, -y) by physical ray coordinates, independent of flatten order.
    cells = (starts[:, :2] / pattern.resolution).round().long().tolist()
    ids = {tuple(cell): i for i, cell in enumerate(cells)}
    assert len(ids) == 693
    perm = [ids[x, -y] for x, y in cells]
    assert perm[346] == 346 and perm[379] == 313
    print("693 ray indices OK: 0->%d, 346->346, 379->313" % perm[0])
    if fn is None:
        return

    def reflect(x):
        return fn(x, pattern=pattern)

    for dtype in (torch.float32, torch.float64):
        for shape in ((693,), (0, 693), (4096, 693), (24, 4, 693)):
            x = torch.arange(2 * torch.Size(shape).numel(), device=device, dtype=dtype)
            x = x.reshape(*shape[:-1], 1386)[..., ::2]
            before = x.clone()
            out = reflect(x)
            torch.testing.assert_close(out, before[..., perm], rtol=0, atol=0)
            assert torch.equal(x, before)
            torch.testing.assert_close(reflect(out), before, rtol=0, atol=0)
    small = pattern.replace(size=[.2, .1], resolution=.05)
    probe = torch.arange(15, device=device).float()
    torch.testing.assert_close(fn(probe, pattern=small), probe.reshape(3, 5).flip(0).flatten())
    for shape, pat in [((), pattern), ((2, 692), pattern), ((2, 900), pattern),
                       ((693,), pattern.replace(ordering="yx"))]:
        try:
            fn(torch.zeros(shape, device=device), pattern=pat)
        except ValueError:
            continue
        raise AssertionError(f"Expected ValueError for {shape}, {pat.ordering}")
    check_sampling(foot_mirror, device, reflect)
    print(f"{device}: height scan, 3x5 grid, double mirror and patch consistency OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--height", action="store_true", help="Also check Critic map reflection")
    args = parser.parse_args()
    if args.reference_only:
        print("Reference only: core mirror function not tested")
        mirror = reference
    else:
        from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_symmetry import (
            wys_mirror_foothold_scan as mirror,
        )
    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        check_sampling(mirror, device)
        if not args.reference_only:
            check_mirror(mirror, device)

        if args.height:
            height_fn = None
            if not args.reference_only:
                from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_symmetry import (
                    wys_mirror_height_scan as height_fn,
                )
            check_height(height_fn, mirror, device)
