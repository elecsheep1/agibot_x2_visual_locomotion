"""Check both WYS pit variants, square rings, physical mesh and spawn origins."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from isaaclab.terrains.height_field import utils

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.terrain import hf_terrains, terrains_cfg
from x2_visual_locomotion.tasks.manager_based.locomotion.terrain.generator import SeededTerrainGeneratorCfg
from x2_visual_locomotion.tasks.manager_based.locomotion.terrain.wys_terrain_cfg import WYS_PIT


def check():
    cfg = WYS_PIT
    assert type(cfg) is terrains_cfg.PitGapTerrainCfg and cfg.function is hf_terrains.pit_gap_terrain
    assert cfg.proportion == .05 and cfg.pit_depth_range == (.1, .4)
    assert cfg.platform_height_range == (.1, .6) and cfg.gap_width_range == (.1, .4)
    assert (cfg.pit_width, cfg.ground_width, cfg.gap_depth, cfg.border_width) == (3.5, .6, 1., .25)
    tile = cfg.replace(size=(8., 8.), horizontal_scale=.1, vertical_scale=.005, slope_threshold=.8)
    for difficulty, gap, offsets in [(0., 1, (-20, 20)), (.5, 2, (-50, 70)), (1., 4, (-80, 120))]:
        for choice, center in enumerate(offsets):
            with patch.object(hf_terrains, "randint", return_value=choice) as draw, patch.object(
                utils, "convert_height_field_to_mesh", wraps=utils.convert_height_field_to_mesh
            ) as convert:
                meshes, origin = tile.function(difficulty, tile)
            draw.assert_called_once_with(0, 1)
            hf = convert.call_args.args[0]
            assert hf.shape == (81, 81) and hf.dtype == np.int16
            # Independent reference: paint nested squares outside-in using measured grid dimensions.
            expected = np.zeros_like(hf)
            for start in reversed(range(22, 38, 5 + gap)):
                end = min(start + gap - 1, 37)
                expected[40-end:41+end, 40-end:41+end] = -200
                expected[41-start:40+start, 41-start:40+start] = 0
            expected[24:57, 24:57] = center
            np.testing.assert_array_equal(hf, expected)
            np.testing.assert_allclose(origin, [4., 4., center * .005])
            mesh, = meshes
            assert len(mesh.faces) and np.isfinite(mesh.vertices).all()
            np.testing.assert_allclose(mesh.bounds[:, 2], [-1., max(center * .005, 0.)], atol=1e-6)
            print(f"d={difficulty}: center={origin[2]:+.3f} m gap={gap} cells OK")
    gen = SeededTerrainGeneratorCfg(
        seed=42, size=(8., 8.), num_rows=10, num_cols=1, curriculum=True, use_cache=False,
        border_width=0., horizontal_scale=.1, vertical_scale=.005, slope_threshold=.8,
        sub_terrains={"pit": cfg.copy()},
    )
    terrain = gen.class_type(cfg=gen, device="cpu")
    origins = terrain.terrain_origins
    assert origins.shape == (10, 1, 3) and np.isfinite(origins).all()
    assert np.isfinite(terrain.terrain_mesh.vertices).all()
    assert origins[..., 2].min() < 0 < origins[..., 2].max()
    print("WYS pit gap 10 x 1 OK")


if __name__ == "__main__":
    check()
