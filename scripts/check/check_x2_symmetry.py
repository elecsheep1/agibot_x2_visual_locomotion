"""Check X2 joint permutation against exported ActionManager and PhysX records."""
import argparse
import csv
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / "source/x2_visual_locomotion/x2_visual_locomotion/tasks/manager_based/locomotion/mdp/symmetry.py"


def reference():
    with (ROOT / "logs/wys_runner/actions.csv").open(newline="") as f:
        actions = list(csv.DictReader(f))
    with (ROOT / "logs/x2_symmetry/axes.csv").open(newline="") as f:
        axes = list(csv.DictReader(f))
    names = [r["joint_name"] for r in actions]
    assert len(names) == len(set(names)) == len(axes) == 31
    expected = []
    for i, name in enumerate(names):
        assert int(actions[i]["action_index"]) == int(axes[i]["index"]) == i
        assert axes[i]["joint"] == name, (i, name, axes[i]["joint"])
        side, _, rest = name.partition("_")
        other = {"left": "right", "right": "left"}.get(side, side)
        j = names.index(f"{other}_{rest}")
        assert j == int(axes[i]["mirror_index"]), (i, name, j)
        expected.append(j)
    return names, expected


def validate(names, expected, pairs, singles, perm):
    pairs, singles, perm = list(pairs), list(singles), list(perm)
    assert len(pairs) == 13 and len(singles) == 5, "Expected 13 pairs and 5 singles"
    assert all(len(pair) == 2 for pair in pairs), "Pairs must contain only (left, right)"
    ids = [i for pair in pairs for i in pair] + singles
    for label, values in (("declarations", ids), ("permutation", perm)):
        assert all(type(i) is int for i in values), label
        assert sorted(values) == list(range(31)), f"{label}: duplicate, missing or invalid index: {values}"
    for left, right in pairs:
        assert names[left].startswith("left_") and expected[left] == right, (left, right, names[left], names[right])
    for i in singles:
        assert expected[i] == i, (i, names[i])
    for i, j in enumerate(perm):
        assert j == expected[i], f"{i} {names[i]}: got {j} {names[j]}, expected {expected[i]} {names[expected[i]]}"
        assert perm[j] == i, (i, j)
    import torch
    x = torch.arange(2 * 3 * 31).reshape(2, 3, 31)
    y = x[..., perm]
    assert torch.equal(y[..., perm], x) and torch.equal(x, torch.arange(x.numel()).reshape_as(x))


def validate_signs(names, perm, signs):
    """Reconstruct axial reflection from the exported pelvis-frame axes."""
    import torch

    with (ROOT / "logs/x2_symmetry/axes.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    with (ROOT / "logs/wys_runner/actions.csv").open(newline="") as f:
        actions = list(csv.DictReader(f))
    axes = torch.tensor([[float(row["pelvis_" + k]) for k in "xyz"] for row in rows])
    reflected = axes * torch.tensor([-1., 1., -1.])
    target = (reflected * axes[perm]).sum(-1).sign()
    torch.testing.assert_close(reflected, axes[perm] * target[:, None], rtol=0, atol=1e-4)
    assert target.tolist() == [int(row["sign"]) for row in rows]
    assert len(signs) == 31 and all(type(v) in (int, float) and v in (-1, 1) for v in signs)
    for i, value in enumerate(signs):
        assert value == target[i].item(), f"{i} {names[i]}: got {value}, expected {target[i].item()}"
    sign = torch.tensor(signs, dtype=torch.float32)
    assert torch.equal(sign * sign[perm], torch.ones_like(sign))
    q0 = torch.tensor([float(row["default_rad"]) for row in actions])
    torch.testing.assert_close(q0[perm] * sign, q0, atol=1e-6, rtol=0)
    x = torch.arange(1, 2 * 3 * 31 + 1).reshape(2, 3, 31).float()
    y = x[..., perm] * sign
    assert torch.equal(y[..., perm] * sign, x)
    print(f"X2 axis signs OK: +1={signs.count(1)}, -1={signs.count(-1)}, default pose and double mirror OK")


def validate_mirror(mirror, perm, *, proprio=False):
    """Use a signed permutation matrix built from exported axes as the oracle."""
    import torch

    with (ROOT / "logs/x2_symmetry/axes.csv").open(newline="") as f:
        signs = [int(row["sign"]) for row in csv.DictReader(f)]
    matrix = torch.zeros(31, 31, dtype=torch.float64)
    for dst, src in enumerate(perm):
        matrix[src, dst] = signs[dst]
    if proprio:
        # Polar vector S, axial vector det(S)*S, commands (vx, vy, wz).
        polar = torch.diag(torch.tensor([1., -1., 1.], dtype=torch.float64))
        axial = -polar
        command = torch.diag(torch.cat((polar.diag()[:2], axial.diag()[2:])))
        matrix = torch.block_diag(polar, axial, polar, command, matrix, matrix)
    width = matrix.shape[0]
    label = mirror.__name__
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for device in devices:
        for dtype in (torch.float32, torch.float64):
            for shape in ((width,), (0, width), (4096, width), (24, 4, width)):
                # Sliced storage resembles a joint term inside a larger observation.
                x = torch.arange(1, 1 + torch.Size(shape).numel() * 2, device=device,
                                 dtype=dtype).reshape(*shape[:-1], 2 * width)[..., ::2]
                saved = x.clone()
                expected = (saved.cpu().double() @ matrix).to(x)
                y = mirror(x)
                assert torch.equal(x, saved), f"{label} mutated its input"
                torch.testing.assert_close(y, expected, atol=0, rtol=0)
                torch.testing.assert_close(mirror(y), saved, atol=0, rtol=0)
            basis = torch.eye(width, device=device, dtype=dtype)
            torch.testing.assert_close(mirror(basis), matrix.to(basis), atol=0, rtol=0)
            for shape in ((), (width-1,), (2, width+1), (width, 1), (2, 207), (2, 900)):
                try:
                    mirror(torch.zeros(shape, device=device, dtype=dtype))
                except ValueError:
                    continue
                raise AssertionError(f"Expected ValueError for {shape}")
        print(f"{label} OK on {device}: reference, shape, dtype, device, input, double mirror, invalid widths")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-only", action="store_true", help="Check exported data only")
    parser.add_argument("--signs", action="store_true", help="Also check _JOINT_SIGN against joint axes")
    parser.add_argument("--mirror", action="store_true", help="Check signs and mirror_joints()")
    parser.add_argument("--proprio", action="store_true", help="Also test mirror_proprioception()")
    args = parser.parse_args()
    if args.proprio:
        args.mirror = True
    if args.mirror and args.reference_only:
        parser.error("--mirror requires the core module")
    names, expected = reference()
    if args.reference_only:
        pairs = [(i, expected[i]) for i, n in enumerate(names) if n.startswith("left_")]
        singles = [i for i, j in enumerate(expected) if i == j]
        validate(names, expected, pairs, singles, expected)
        print("Reference only OK (core module not tested):", expected)
    else:
        if not MODULE.is_file():
            parser.error(f"Create {MODULE} first")
        module = runpy.run_path(str(MODULE))
        validate(names, expected, module["_JOINT_PAIRS"], module["_JOINT_SINGLES"], module["_JOINT_PERM"])
        print("X2 joint permutation OK: 13 pairs, 5 singles, 31 indices, batched double swap")
    if args.signs or args.mirror:
        if args.reference_only:
            with (ROOT / "logs/x2_symmetry/axes.csv").open(newline="") as f:
                signs = [int(row["sign"]) for row in csv.DictReader(f)]
        else:
            if "_JOINT_SIGN" not in module:
                parser.error("Define _JOINT_SIGN in mdp/symmetry.py first")
            signs = list(module["_JOINT_SIGN"])
        validate_signs(names, expected, signs)
    if args.mirror:
        if "mirror_joints" not in module:
            parser.error("Define mirror_joints in mdp/symmetry.py first")
        validate_mirror(module["mirror_joints"], expected)
    if args.proprio:
        if "mirror_proprioception" not in module:
            parser.error("Define mirror_proprioception in mdp/symmetry.py first")
        validate_mirror(module["mirror_proprioception"], expected, proprio=True)
