"""Check WYS terrain RNGs, column order, difficulties and real CPU meshes."""
import random
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from isaaclab.terrains import TerrainGeneratorCfg

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.terrain.generator import (
    SeededTerrainGenerator, SeededTerrainGeneratorCfg,
)
from x2_visual_locomotion.tasks.manager_based.locomotion.terrain.wys_terrain_cfg import WYS_STANDARD_TERRAINS


def make_cfg(seed, cls=SeededTerrainGeneratorCfg):
    return cls(
        seed=seed, curriculum=True, use_cache=False, num_rows=3, num_cols=4,
        size=(8., 8.), border_width=0., horizontal_scale=.1, vertical_scale=.005,
        slope_threshold=.8, difficulty_range=(.2, .8),
        sub_terrains={k: WYS_STANDARD_TERRAINS[k].copy() for k in ("boxes", "random_rough")},
    )


def build(cfg, outer):
    random.seed(outer)
    np.random.seed(outer)
    torch.manual_seed(outer)
    return cfg.class_type(cfg=cfg, device="cpu")


def equal(a, b):
    for left, right in ((a.terrain_mesh.vertices, b.terrain_mesh.vertices),
                        (a.terrain_mesh.faces, b.terrain_mesh.faces),
                        (a.terrain_origins, b.terrain_origins)):
        np.testing.assert_array_equal(left, right)


def check():
    assert make_cfg(None).class_type is SeededTerrainGenerator
    equal(build(make_cfg(None), 19), build(make_cfg(None, TerrainGeneratorCfg), 19))
    print("seed=None matches native Isaac Lab OK")
    a = build(make_cfg(42), 9)
    equal(a, build(make_cfg(42), 777))
    b = build(make_cfg(43), 9)
    assert not np.array_equal(a.terrain_mesh.vertices, b.terrain_mesh.vertices)
    print("Real mesh, faces, origins and changed seed OK")

    # Probe at mesh entry, before any terrain-specific draws.
    for seed in (0, 42):
        cfg = make_cfg(seed)
        order = [cfg.sub_terrains["boxes"]] * 3 + [cfg.sub_terrains["random_rough"]]
        rng = np.random.default_rng(seed)
        calls = []
        original = SeededTerrainGenerator._get_terrain_mesh

        def probe(self, difficulty, cfg):
            col, row = divmod(len(calls), 3)
            assert cfg is order[col]
            target = .2 + .6 * (row + rng.uniform()) / 3
            assert abs(difficulty - target) < 1e-12
            tile = (seed * 6364136223846793005 + col * 1000003 + row * 10007) % 2**32
            assert np.random.random() == np.random.RandomState(tile).random()
            assert random.random() == random.Random(tile).random()
            assert torch.rand(()).item() == torch.rand((), generator=torch.Generator().manual_seed(tile)).item()
            calls.append(tile)
            return original(self, difficulty, cfg)

        with patch.object(SeededTerrainGenerator, "_get_terrain_mesh", probe):
            build(cfg, 123)
        assert len(set(calls)) == 12
        assert random.random() == random.Random(123).random()
        assert torch.rand(()).item() == torch.rand((), generator=torch.Generator().manual_seed(123)).item()
        # Upstream seeds NumPy in __init__ before snapshotting the curriculum RNGs.
        assert np.random.random() == np.random.RandomState(seed).random()
        print(f"seed={seed}: 12 tile seeds, difficulty, column order and CPU RNG restoration OK")
    print("WYS SeededTerrainGenerator OK")


if __name__ == "__main__":
    check()
