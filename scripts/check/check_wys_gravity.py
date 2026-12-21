"""Unit tests for WYS gravity assistance. No forces or simulator required."""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


def verify(fraction, read_levels, device):
    cases = [
        ([-1, 0, 1, 2, 3, 4, 5], .5, 4., [.5, .5, .375, .25, .125, 0., 0.]),
        ([2.0625, 1.5625, 3.5], .5, 4., [.2421875, .3046875, .0625]),
        ([0, 1, 2], .2, 2., [.8, .4, 0.]),
        ([0, 1, 2], 1., 4., [0., 0., 0.]),
        ([], .5, 4., []),
    ]
    for values, offset, cutoff, target in cases:
        x = torch.tensor(values, device=device)
        saved = x.clone()
        y = fraction(x, init_offset=offset, cutoff_level=cutoff)
        torch.testing.assert_close(y, torch.tensor(target, device=device), rtol=0, atol=1e-6)
        assert torch.equal(saved, x)
    state = {}
    levels = torch.tensor([0, 1, 3, 5], device=device)
    ids = torch.tensor([3, 0, 2], device=device)
    env = SimpleNamespace(device=device, curriculum_manager=SimpleNamespace(_curriculum_state=state),
                          scene=SimpleNamespace(terrain=SimpleNamespace(terrain_levels=levels)))
    for missing in (True, False):
        if not missing:
            state["terrain_levels"] = None
        assert torch.equal(read_levels(env, ids), levels[ids])
    for shared in (0., 2.0625, torch.tensor(1.5625, device=device), torch.tensor([2.25], device=device)):
        state["terrain_levels"] = shared
        result = read_levels(env, ids)
        torch.testing.assert_close(result, torch.full((3,), float(shared), device=device))
        assert read_levels(env, ids[:0]).shape == (0,)
    state["terrain_levels"] = levels.float().mean()
    torch.testing.assert_close(fraction(read_levels(env, ids), .5, 4.), torch.full((3,), .21875, device=device))
    print(f"WYS gravity OK ({device}): clamp, fractional levels, shared priority, fallback and subset IDs")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/x2_visual_locomotion"))
    from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_events import (
        wys_assist_fraction, _wys_terrain_levels,
    )
    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        verify(wys_assist_fraction, _wys_terrain_levels, device)
