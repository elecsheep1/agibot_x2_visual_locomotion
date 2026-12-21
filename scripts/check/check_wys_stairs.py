"""Check WYS stair geometry in local coordinates and in a seeded curriculum."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.terrain import mesh_terrains, terrains_cfg
from x2_visual_locomotion.tasks.manager_based.locomotion.terrain.generator import SeededTerrainGeneratorCfg
from x2_visual_locomotion.tasks.manager_based.locomotion.terrain.wys_terrain_cfg import WYS_STAIRS_TERRAINS


def check():
    names = ("pyramid_stairs", "pyramid_stairs_inv")
    assert tuple(WYS_STAIRS_TERRAINS) == names
    classes = (terrains_cfg.PyramidStairsTerrainCfg, terrains_cfg.InvertedPyramidStairsTerrainCfg)
    functions = (mesh_terrains.pyramid_stairs_terrain, mesh_terrains.inverted_pyramid_stairs_terrain)
    for name, cls, func in zip(names, classes, functions):
        cfg = WYS_STAIRS_TERRAINS[name]
        assert type(cfg) is cls and cfg.function is func
        assert cfg.proportion == .15 and cfg.step_height_range == (.1, .25)
        assert cfg.step_width_range == (.25, .30) and cfg.platform_width == 2. and cfg.border_width == 1.

    for seed in (0, 42, 7, 4):
        width = np.random.RandomState(seed).uniform(.25, .30)
        n = int(2. / width) + 1
        center = 6. - 2 * n * width
        for difficulty in (0., .5, 1.):
            h = .1 + difficulty * .15
            for name, sign in zip(names, (1, -1)):
                cfg = WYS_STAIRS_TERRAINS[name].replace(size=(8., 8.))
                np.random.seed(seed)
                boxes, origin = cfg.function(difficulty, cfg)
                assert len(boxes) == 4 + 4 * n + 1
                assert all(m.is_volume and np.isfinite(m.vertices).all() for m in boxes)
                np.testing.assert_allclose([m.bounds[1, 2] for m in boxes[:4]], 0., atol=1e-9)
                for k in range(n):
                    ring = boxes[4 + 4*k:8 + 4*k]
                    np.testing.assert_allclose([m.bounds[1, 2] for m in ring], sign * (k+1) * h)
                    np.testing.assert_allclose([min(m.extents[:2]) for m in ring], width)
                    np.testing.assert_allclose(ring[0].bounds[:, 1], [7-(k+1)*width, 7-k*width])
                np.testing.assert_allclose(boxes[-1].extents[:2], [center, center])
                np.testing.assert_allclose(origin, [4., 4., sign * (n+1) * h])
                np.testing.assert_allclose(boxes[-1].bounds[1, 2], origin[2])
        print(f"seed={seed} width={width:.5f} rings={n} center={center:.5f} m: both directions OK")

    cfg = SeededTerrainGeneratorCfg(
        size=(8., 8.), seed=42, curriculum=True, use_cache=False,
        num_rows=10, num_cols=2, border_width=0.,
        sub_terrains={name: value.copy() for name, value in WYS_STAIRS_TERRAINS.items()},
    )
    terrain = cfg.class_type(cfg=cfg, device="cpu")
    origins = terrain.terrain_origins
    assert origins.shape == (10, 2, 3) and np.isfinite(origins).all()
    assert (origins[:, 0, 2] > 0).all() and (origins[:, 1, 2] < 0).all()
    assert np.isfinite(terrain.terrain_mesh.vertices).all()
    print("10 rows x 2 stair columns OK")
    print("WYS stairs OK")


if __name__ == "__main__":
    check()
