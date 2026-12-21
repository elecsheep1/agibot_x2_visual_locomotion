"""Training terrain configurations for Watch Your Step."""

import isaaclab.terrains as terrain_gen

from .terrains_cfg import (
    PyramidStairsTerrainCfg,
    InvertedPyramidStairsTerrainCfg,
    SteppingStonesTerrainCfg,
    PitGapTerrainCfg,
)


# -- WYS pyramid stairs terrains
WYS_STAIRS_TERRAINS = {

    # -- Pyramid stairs
    "pyramid_stairs": PyramidStairsTerrainCfg(
        proportion=0.15,
        step_height_range=(0.1, 0.25),
        step_width_range=(0.25, 0.3),
        platform_width=2.0,
        border_width=1.0,
    ),

    # -- Inverted pyramid stairs
    "pyramid_stairs_inv": InvertedPyramidStairsTerrainCfg(
        proportion=0.15,
        step_height_range=(0.1, 0.25),
        step_width_range=(0.25, 0.3),
        platform_width=2.0,
        border_width=1.0,
    ),
}


# -- Standard Isaac Lab terrains used by WYS
WYS_STANDARD_TERRAINS = {

    # -- Random boxes
    "boxes": terrain_gen.MeshRandomGridTerrainCfg(
        proportion=0.15,
        grid_width=0.45,
        grid_height_range=(0.05, 0.3),
        platform_width=2.0,
    ),

    # -- Random rough terrain
    "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
        proportion=0.05,
        noise_range=(0.02, 0.10),
        noise_step=0.02,
        border_width=0.25,
    ),

    # -- Pyramid slope
    "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
        proportion=0.075,
        slope_range=(0.0, 0.55),
        platform_width=2.0,
        border_width=0.25,
    ),

    # -- Inverted pyramid slope
    "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
        proportion=0.05,
        slope_range=(0.0, 0.55),
        platform_width=2.0,
        border_width=0.25,
    ),

    # -- Flat terrain
    "flat": terrain_gen.MeshPlaneTerrainCfg(
        proportion=0.025,
    ),
}


# -- WYS stepping stones terrain
WYS_STEPPING_STONES = SteppingStonesTerrainCfg(
    proportion=0.3,
    stone_height_limit=(-0.05, 0.05),
    stone_width_range=(0.5, 0.3),
    stone_distance_range=(0.1, 0.2),
    platform_width=2.0,
    holes_depth_range=(-0.3, -3.0),
)


# -- WYS pit gap terrain
WYS_PIT = PitGapTerrainCfg(
    proportion=0.05,
    pit_depth_range=(0.1, 0.4),
    platform_height_range=(0.1, 0.6),
    gap_width_range=(0.1, 0.4),
    pit_width=3.5,
    ground_width=0.6,
    gap_depth=1.0,
    border_width=0.25,
)


# -- Complete WYS training terrain configuration
WYS_TRAINING_TERRAINS_CFG = terrain_gen.TerrainGeneratorCfg(

    # -- Lazy loading of the seeded terrain generator
    class_type=f"{__package__}.generator:SeededTerrainGenerator",

    # -- Terrain dimensions
    size=(8.0, 8.0),
    border_width=20.0,

    # -- Terrain layout
    num_rows=10,
    num_cols=20,

    # -- Height field resolution
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.8,

    # -- Terrain generation
    curriculum=True,
    use_cache=False,

    # -- Training terrain distribution
    sub_terrains={
        **WYS_STAIRS_TERRAINS,
        **WYS_STANDARD_TERRAINS,
        "stepping_stones": WYS_STEPPING_STONES,
        "pit": WYS_PIT,
    },
)