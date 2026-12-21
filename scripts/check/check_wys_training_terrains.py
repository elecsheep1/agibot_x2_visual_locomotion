"""Generate the complete WYS training map and inspect actual tile placement on CPU."""
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.terrain.generator import (
    SeededTerrainGenerator, SeededTerrainGeneratorCfg,
)
from x2_visual_locomotion.tasks.manager_based.locomotion.terrain.wys_terrain_cfg import (
    WYS_PIT, WYS_STAIRS_TERRAINS, WYS_STANDARD_TERRAINS, WYS_STEPPING_STONES, WYS_TRAINING_TERRAINS_CFG,
)

NAMES = ("pyramid_stairs", "pyramid_stairs_inv", "boxes", "random_rough", "hf_pyramid_slope",
         "hf_pyramid_slope_inv", "flat", "stepping_stones", "pit")
COUNTS = (3, 3, 3, 1, 2, 1, 0, 6, 1)


class InspectGenerator(SeededTerrainGenerator):
    """Observe the existing generator without changing sampling or construction."""
    def _get_terrain_mesh(self, difficulty, cfg):
        self.last_difficulty = difficulty
        return super()._get_terrain_mesh(difficulty, cfg)

    def _add_sub_terrain(self, mesh, origin, row, col, sub_terrain_cfg):
        name = next(k for k, v in self.cfg.sub_terrains.items() if v is sub_terrain_cfg)
        assert (row, col) not in self.tiles
        assert row / 10 <= self.last_difficulty < (row + 1) / 10
        assert len(mesh.faces) and np.isfinite(mesh.vertices).all()
        self.tiles[row, col] = name
        return super()._add_sub_terrain(mesh, origin, row, col, sub_terrain_cfg)

    def __init__(self, cfg):
        self.tiles = {}
        super().__init__(cfg, device="cpu")


def check():
    cfg = WYS_TRAINING_TERRAINS_CFG.copy()
    assert cfg.class_type in (SeededTerrainGenerator, f"{SeededTerrainGenerator.__module__}:SeededTerrainGenerator")
    assert cfg.curriculum and not cfg.use_cache and cfg.seed is None
    assert cfg.size == (8., 8.) and cfg.border_width == 20. and cfg.difficulty_range == (0., 1.)
    assert (cfg.num_rows, cfg.num_cols) == (10, 20)
    assert (cfg.horizontal_scale, cfg.vertical_scale, cfg.slope_threshold) == (.1, .005, .8)
    assert tuple(cfg.sub_terrains) == NAMES
    expected = {**WYS_STAIRS_TERRAINS, **WYS_STANDARD_TERRAINS, "stepping_stones": WYS_STEPPING_STONES, "pit": WYS_PIT}
    for k, v in cfg.sub_terrains.items():
        assert type(v) is type(expected[k]) and v.to_dict() == expected[k].to_dict(), k
    weights = [v.proportion for v in cfg.sub_terrains.values()]
    np.testing.assert_allclose(weights, [.15, .15, .15, .05, .075, .05, .025, .30, .05])
    assert np.isclose(sum(weights), 1.)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    terrain = InspectGenerator(cfg)
    columns = np.repeat(NAMES, COUNTS).tolist()
    assert len(terrain.tiles) == 200
    for row in range(10):
        assert [terrain.tiles[row, col] for col in range(20)] == columns, row
    counts = Counter(terrain.tiles.values())
    print("Actual tiles:", {k: counts[k] for k in NAMES})
    xyz = terrain.terrain_origins
    assert xyz.shape == (10, 20, 3) and np.isfinite(xyz).all()
    np.testing.assert_allclose(xyz[..., :2], np.stack(np.meshgrid(
        np.arange(-36, 37, 8), np.arange(-76, 77, 8), indexing="ij"), axis=-1))
    assert (xyz[:, :3, 2] > 0).all() and (xyz[:, 3:6, 2] < 0).all()
    np.testing.assert_allclose(xyz[:, 13:19, 2], 0.)
    assert np.all((xyz[:, 19, 2] >= -.4) & (xyz[:, 19, 2] <= .6))
    mesh = terrain.terrain_mesh
    assert np.isfinite(mesh.vertices).all()
    np.testing.assert_allclose(mesh.bounds[:, :2], [[-60., -100.], [60., 100.]])
    print("Origins:", xyz.shape, "mesh:", len(mesh.vertices), "vertices,", len(mesh.faces), "faces")
    print("WYS training terrains 10 x 20 OK")


if __name__ == "__main__":
    check()
