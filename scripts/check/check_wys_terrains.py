"""Check the five built-in WYS training terrains without registering a partial mix."""
import sys
from pathlib import Path

import isaaclab.terrains as terrain_gen
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.terrain.wys_terrain_cfg import WYS_STANDARD_TERRAINS


def check():
    slope = dict(slope_range=(0., .55), platform_width=2., border_width=.25)
    expected = {
        "boxes": (terrain_gen.MeshRandomGridTerrainCfg, .15,
                  dict(grid_width=.45, grid_height_range=(.05, .3), platform_width=2.)),
        "random_rough": (terrain_gen.HfRandomUniformTerrainCfg, .05,
                         dict(noise_range=(.02, .10), noise_step=.02, border_width=.25)),
        "hf_pyramid_slope": (terrain_gen.HfPyramidSlopedTerrainCfg, .075, slope),
        "hf_pyramid_slope_inv": (terrain_gen.HfInvertedPyramidSlopedTerrainCfg, .05, slope),
        "flat": (terrain_gen.MeshPlaneTerrainCfg, .025, {}),
    }
    assert list(WYS_STANDARD_TERRAINS) == list(expected)
    for name, (cls, weight, params) in expected.items():
        cfg = WYS_STANDARD_TERRAINS[name]
        assert type(cfg) is cls and cfg.proportion == weight, name
        for key, value in params.items():
            assert getattr(cfg, key) == value, (name, key, getattr(cfg, key), value)
        # Generate one easy and one difficult tile in isolation, preserving the original weights.
        generator = terrain_gen.TerrainGeneratorCfg(
            size=(8., 8.), num_rows=2, num_cols=1, seed=42, curriculum=True,
            horizontal_scale=.1, vertical_scale=.005, slope_threshold=.8, use_cache=False,
            border_width=0., sub_terrains={name: cfg.copy()},
        )
        result = generator.class_type(cfg=generator, device="cpu")
        mesh = result.terrain_mesh
        assert len(mesh.faces) and np.isfinite(mesh.vertices).all()
        assert result.terrain_origins.shape == (2, 1, 3) and np.isfinite(result.terrain_origins).all()
        # Exclude border geometry by checking the two generated tiles directly.
        for tile in result.terrain_meshes[:2]:
            assert (np.ptp(tile.vertices[:, 2]) == 0) == (name == "flat"), name
        print(name, "OK", len(mesh.faces), "faces")
    weights = [v.proportion for v in WYS_STANDARD_TERRAINS.values()]
    assert np.isclose(sum(weights), .35)
    # Project the official full mix onto Isaac Lab's discrete columns.
    proportions = np.array([.15, .15, *weights, .30, .05])
    indices = np.searchsorted(np.cumsum(proportions / proportions.sum()), np.arange(20) / 20 + .001, side="right")
    counts = np.bincount(indices, minlength=9).tolist()
    assert counts == [3, 3, 3, 1, 2, 1, 0, 6, 1], counts
    print("Official 20-column projection:", counts)
    print("WYS standard terrains OK")


if __name__ == "__main__":
    check()
