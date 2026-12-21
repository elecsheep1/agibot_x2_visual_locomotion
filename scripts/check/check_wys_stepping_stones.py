"""Check WYS stone parameters, discretized heights, meshes and curriculum origins."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from isaaclab.terrains.height_field import utils

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.terrain import hf_terrains, terrains_cfg
from x2_visual_locomotion.tasks.manager_based.locomotion.terrain.generator import SeededTerrainGeneratorCfg
from x2_visual_locomotion.tasks.manager_based.locomotion.terrain.wys_terrain_cfg import WYS_STEPPING_STONES


def check():
    cfg = WYS_STEPPING_STONES
    assert type(cfg) is terrains_cfg.SteppingStonesTerrainCfg
    assert cfg.function is hf_terrains.stepping_stones_terrain
    assert cfg.proportion == .3 and cfg.platform_width == 2.
    assert cfg.stone_width_range == (.5, .3) and cfg.stone_distance_range == (.1, .2)
    assert cfg.stone_height_limit == (-.05, .05) and cfg.holes_depth_range == (-.3, -3.)
    tile = cfg.replace(size=(8., 8.), horizontal_scale=.1, vertical_scale=.005, slope_threshold=.8)
    for difficulty, width, gap, limit, floor in (
        (0., 5, 1, 0, -60), (.5, 4, 1, 0, -330), (.9, 3, 1, 8, -546), (1., 2, 2, 10, -600)
    ):
        np.random.seed(42)
        with patch.object(utils, "convert_height_field_to_mesh", wraps=utils.convert_height_field_to_mesh) as convert:
            meshes, origin = tile.function(difficulty, tile)
        hf = convert.call_args.args[0]
        assert hf.shape == (81, 81) and hf.dtype == np.int16
        assert not hf[30:50, 30:50].any()
        assert hf.min() == floor, (difficulty, hf.min())
        stones = hf[hf != floor]
        assert np.abs(stones).max() <= limit and (not limit or np.ptp(stones) > 0)
        # Every row of stones is separated by a full strip of pit cells outside the center.
        for j in range(25):
            assert bool((hf[1:-1, j+1] == floor).all()) == (j % (width+gap) >= width)
        np.testing.assert_allclose(origin, [4., 4., 0.])
        mesh, = meshes
        assert len(mesh.faces) and np.isfinite(mesh.vertices).all()
        np.testing.assert_allclose(mesh.bounds[0, 2], floor * .005, atol=1e-6)
        print(f"d={difficulty}: width={width} gap={gap} cells, floor={floor*.005:.3f} m OK")
    gen = SeededTerrainGeneratorCfg(
        seed=42, size=(8., 8.), num_rows=10, num_cols=6, curriculum=True, use_cache=False,
        border_width=0., horizontal_scale=.1, vertical_scale=.005, slope_threshold=.8,
        sub_terrains={"stepping_stones": cfg.copy()},
    )
    terrain = gen.class_type(cfg=gen, device="cpu")
    assert terrain.terrain_origins.shape == (10, 6, 3)
    assert np.isfinite(terrain.terrain_mesh.vertices).all() and np.isfinite(terrain.terrain_origins).all()
    np.testing.assert_allclose(terrain.terrain_origins[:, :, 2], 0.)
    print("WYS stepping stones 10 x 6 OK")


if __name__ == "__main__":
    check()
