"""Check WYS foothold queries on a centered elevation grid without simulation."""
import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/x2_visual_locomotion"))

from x2_visual_locomotion.utils.grid_sampling import xy_to_grid


def check_coordinates():
    # Last dimension is (x, y), including for the returned (column, row).
    points = torch.tensor([
        [[0.0, 0.0], [0.30, 0.10]],
        [[-0.80, -0.50], [0.80, 0.50]],
        [[-0.12, 0.08], [0.90, -0.60]],
    ])
    expected = torch.tensor([
        [[16, 10], [22, 12]],
        [[0, 0], [32, 20]],
        [[14, 12], [34, -2]],
    ])
    indices = xy_to_grid(points, (21, 33), 0.05)
    torch.testing.assert_close(indices, expected)
    col, row = indices[0].unbind(-1)
    torch.testing.assert_close(row * 33 + col, torch.tensor([346, 418]))

    # Detect hard-coded resolution or map dimensions.
    other = xy_to_grid(points[:1], (11, 17), 0.1)
    torch.testing.assert_close(other, torch.tensor([[[8, 5], [11, 6]]]))
    print("WYS grid coordinates OK")


def check_offsets():
    from x2_visual_locomotion.utils.grid_sampling import make_patch_offsets

    # Independent row-major reference: x changes fastest.
    for size in (1, 3, 7, 9):
        radius = size // 2
        axis = range(-radius, radius + 1)
        expected = torch.tensor([[x, y] for y in axis for x in axis], dtype=torch.long)
        offsets = make_patch_offsets(size, device="cpu", ordering="xy")
        torch.testing.assert_close(offsets, expected)
        wys = make_patch_offsets(size, device="cpu", ordering="yx")
        torch.testing.assert_close(wys, torch.tensor([[x, y] for x in axis for y in axis]))
        if size == 7:
            k = torch.arange(-3, 4)
            off_x, off_y = torch.meshgrid(k, k, indexing="ij")
            torch.testing.assert_close(wys, torch.stack((off_x.flatten(), off_y.flatten()), dim=1))
            print("Official WYS offsets 49/49 OK")
            center = xy_to_grid(torch.zeros(2), (21, 33), 0.05)
            x, y = (center + offsets).unbind(-1)
            flat = y * 33 + x
            torch.testing.assert_close(flat[[0, 24, 25, 31, 48]], torch.tensor([244, 346, 347, 379, 448]))

    try:
        make_patch_offsets(7, device="cpu", ordering="invalid")
    except ValueError:
        pass
    else:
        raise AssertionError("Unsupported ordering accepted")
    for invalid in (-1, 0, 2, 6):
        try:
            make_patch_offsets(invalid, device="cpu", ordering="xy")
        except ValueError:
            continue
        raise AssertionError(f"Expected ValueError for patch size {invalid}")
    print("WYS patch offsets OK")


def check_patch_indices():
    from x2_visual_locomotion.utils.grid_sampling import (
        make_patch_offsets, make_patch_indices,
    )

    points = torch.tensor([
        [[0.25, -0.10], [0.50, 0.10]],
        [[-0.80, -0.50], [0.90, -0.60]],
    ])
    centers = xy_to_grid(points, (21, 33), 0.05)
    offsets = make_patch_offsets(7, device="cpu", ordering="xy")
    indices = make_patch_indices(centers, offsets)
    assert indices.shape == (2, 2, 49, 2)
    torch.testing.assert_close(indices[:, :, 24], centers)
    # Independent oracle, including the out-of-bounds center before step 4.4.
    for env_id, pair in enumerate([[(21, 8), (26, 12)], [(0, 0), (34, -2)]]):
        for point_id, (x, y) in enumerate(pair):
            expected = [[x + dx, y + dy] for dy in range(-3, 4) for dx in range(-3, 4)]
            torch.testing.assert_close(indices[env_id, point_id], torch.tensor(expected))

    # Distinct axis sizes catch accidental swaps of batch and point dimensions.
    centers = torch.arange(12).reshape(2, 3, 2)
    small = make_patch_indices(centers, make_patch_offsets(3, device="cpu", ordering="xy"))
    assert small.shape == (2, 3, 9, 2)
    torch.testing.assert_close(small[:, :, 4], centers)
    print("WYS patch indices OK")


def check_flat_indices():
    from x2_visual_locomotion.utils.grid_sampling import (
        grid_to_flat_indices, make_patch_indices, make_patch_offsets,
    )

    # A numbered map with replicated edges provides an independent 2D lookup.
    import torch.nn.functional as F

    for ny, nx, size in [(21, 33, 7), (4, 6, 3)]:
        centers = torch.tensor([
            [[0, 0], [nx - 1, 0], [nx // 2, ny // 2]],
            [[0, ny - 1], [nx - 1, ny - 1], [nx + 1, -2]],
        ])
        xy = make_patch_indices(centers, make_patch_offsets(size, device="cpu", ordering="xy"))
        original = xy.clone()
        flat = grid_to_flat_indices(xy, (ny, nx))
        torch.testing.assert_close(xy, original)
        pad = size // 2 + 2
        grid = torch.arange(ny * nx).reshape(1, ny, nx)
        padded = F.pad(grid, (pad,) * 4, mode="replicate")[0]
        x, y = original.unbind(-1)
        torch.testing.assert_close(flat, padded[y + pad, x + pad])

    # Clamping a flat index alone would silently wrap these into neighboring rows.
    xy = torch.tensor([[[[-1, 10], [33, 10], [16, 10], [16, -1], [16, 21]]]])
    expected = torch.tensor([[[330, 362, 346, 16, 676]]])
    torch.testing.assert_close(grid_to_flat_indices(xy, (21, 33)), expected)
    print("WYS boundary and flat indices OK")


def check_gather():
    from x2_visual_locomotion.utils.grid_sampling import (
        grid_to_flat_indices, make_patch_indices, make_patch_offsets, sample_height_patches,
    )

    # Query identical cells in two maps with different heights.
    maps = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    ids = torch.tensor([[[0, 5, 11], [7, 7, 4]]]).expand(2, -1, -1)
    expected = torch.tensor([[[0., 5., 11.], [7., 7., 4.]],
                             [[12., 17., 23.], [19., 19., 16.]]])
    torch.testing.assert_close(sample_height_patches(maps, ids), expected)

    # Compare 4.1–4.5 with direct 2D indexing, including non-contiguous maps.
    maps = torch.arange(2 * 693, dtype=torch.float32).reshape(2, 33, 21).transpose(1, 2)
    points = torch.tensor([[[0., 0.], [0.8, 0.5]], [[-0.8, -0.5], [0.25, -0.1]]])
    centers = xy_to_grid(points, maps.shape[-2:], 0.05)
    xy = make_patch_indices(centers, make_patch_offsets(7, device="cpu", ordering="xy"))
    ids = grid_to_flat_indices(xy, maps.shape[-2:])
    actual = sample_height_patches(maps, ids)
    x, y = xy.unbind(-1)
    expected = maps[torch.arange(2)[:, None, None], y.clamp(0, 20), x.clamp(0, 32)]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(sample_height_patches(maps[:1], ids[:1, :1]), expected[:1, :1])
    print("WYS batched height sampling OK")


def check_wys_scan():
    from x2_visual_locomotion.utils.grid_sampling import make_patch_offsets
    from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_sampling import wys_height_scan

    # Distinguish rows, columns and environments without exceeding one metre.
    grid = torch.arange(693, dtype=torch.float32).reshape(21, 33) / 1000
    maps = torch.stack((grid, -grid))
    predictions = torch.tensor([[0.26, -0.11, 0.51, 0.09], [0.8, 0.5, -0.8, -0.5]])
    offsets = make_patch_offsets(7, device="cpu", ordering="yx")
    query = predictions.reshape(2, 2, 2).clone()
    predictions = torch.tensor([[.2, .1, .31, -.15], [.15, .1, .05, -.1]])
    scan = wys_height_scan(maps, predictions, query, offsets, resolution=0.05)
    assert scan.shape == (2, 102)
    torch.testing.assert_close(scan[:, :2], predictions[:, :2])
    torch.testing.assert_close(scan[:, 51:53], predictions[:, 2:])
    # Independent direct slices around (21, 8) and (26, 12).
    torch.testing.assert_close(scan[0, 2:51], grid[5:12, 18:25].T.flatten())
    torch.testing.assert_close(scan[0, 53:], grid[9:16, 23:30].T.flatten())
    padded = torch.nn.functional.pad(maps[1:2], (3,) * 4, mode="replicate")[0]
    torch.testing.assert_close(scan[1, 2:51], padded[-7:, -7:].T.flatten())
    torch.testing.assert_close(scan[1, 53:], padded[:7, :7].T.flatten())

    center_scan = wys_height_scan(maps, predictions, torch.zeros_like(query), offsets, resolution=0.05)
    center = maps[:, 7:14, 13:20].transpose(1, 2).flatten(1)
    torch.testing.assert_close(center_scan[:, 2:51], center)
    torch.testing.assert_close(center_scan[:, 53:], center)
    torch.testing.assert_close(center_scan[:, [0, 1, 51, 52]], predictions)
    assert not torch.equal(scan[:, 2:51], center_scan[:, 2:51])
    for bad, exc in [(query.flatten(1), ValueError), (query.long(), TypeError),
                     (query.to("meta"), ValueError)]:
        try:
            wys_height_scan(maps, predictions, bad, offsets, .05)
        except exc:
            continue
        raise AssertionError("Invalid query accepted")
    # Mirror the physical map along Y, exchange feet and negate lateral coordinates.
    signs = predictions.new_tensor([1., -1.])
    mirrored = wys_height_scan(
        maps.flip(1), (predictions.view(-1, 2, 2).flip(1) * signs).flatten(1),
        query.flip(1) * signs, offsets, resolution=0.05,
    ).view(-1, 2, 51)
    swapped = scan.view(-1, 2, 51).flip(1)
    torch.testing.assert_close(mirrored[..., :2], swapped[..., :2] * signs)
    expected = swapped[..., 2:].reshape(-1, 2, 7, 7).flip(-1)
    torch.testing.assert_close(mirrored[..., 2:], expected.flatten(2))
    print("WYS left/right reflection and 102D scan OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offsets", action="store_true", help="Also test step 4.2.")
    parser.add_argument("--indices", action="store_true", help="Test steps 4.1 through 4.3.")
    parser.add_argument("--flat", action="store_true", help="Test steps 4.1 through 4.4.")
    parser.add_argument("--gather", action="store_true", help="Test steps 4.1 through 4.5.")
    parser.add_argument("--scan", action="store_true", help="Test steps 4.1 through 4.6.")
    args = parser.parse_args()
    check_coordinates()
    if args.offsets or args.indices or args.flat or args.gather or args.scan:
        check_offsets()
    if args.indices or args.flat or args.gather or args.scan:
        check_patch_indices()
    if args.flat or args.gather or args.scan:
        check_flat_indices()
    if args.gather or args.scan:
        check_gather()
    if args.scan:
        check_wys_scan()
