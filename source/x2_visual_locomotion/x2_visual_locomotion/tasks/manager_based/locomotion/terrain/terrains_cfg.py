from dataclasses import MISSING

from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.terrains.height_field import HfTerrainBaseCfg
from isaaclab.utils.configclass import configclass

from . import hf_terrains, mesh_terrains


@configclass
class PyramidStairsTerrainCfg(SubTerrainBaseCfg):
    function = mesh_terrains.pyramid_stairs_terrain
    border_width: float = 0.0
    step_height_range: tuple[float, float] = MISSING
    step_width_range: tuple[float, float] = MISSING
    platform_width: float = 1.0


@configclass
class InvertedPyramidStairsTerrainCfg(PyramidStairsTerrainCfg):
    function = mesh_terrains.inverted_pyramid_stairs_terrain


@configclass
class SteppingStonesTerrainCfg(HfTerrainBaseCfg):
    function = hf_terrains.stepping_stones_terrain
    stone_height_limit: tuple[float, float] = MISSING
    stone_width_range: tuple[float, float] = MISSING
    stone_distance_range: tuple[float, float] = MISSING
    holes_depth_range: tuple[float, float] = MISSING
    platform_width: float = 1.0


@configclass
class PitGapTerrainCfg(HfTerrainBaseCfg):
    function = hf_terrains.pit_gap_terrain
    pit_depth_range: tuple[float, float] = MISSING
    platform_height_range: tuple[float, float] | None = None
    gap_width_range: tuple[float, float] = MISSING
    pit_width: float = 3.5
    ground_width: float = 0.6
    gap_depth: float = 1.0
