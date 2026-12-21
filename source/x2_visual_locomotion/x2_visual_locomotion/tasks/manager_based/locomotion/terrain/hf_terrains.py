from __future__ import annotations

import copy
from collections import defaultdict
from random import randint
from typing import TYPE_CHECKING

import numpy as np
import trimesh

from isaaclab.terrains.height_field.utils import convert_height_field_to_mesh, height_field_to_mesh

if TYPE_CHECKING:
    from . import terrains_cfg


def _center_square(hf: np.ndarray, width_px: int, value: float = 0.0):
    w, l = hf.shape
    hf[(w - width_px) // 2 : (w + width_px) // 2, (l - width_px) // 2 : (l + width_px) // 2] = value


@height_field_to_mesh
def stepping_stones_terrain(difficulty: float, cfg: terrains_cfg.SteppingStonesTerrainCfg) -> np.ndarray:
    def lerp(r):
        return r[0] + difficulty * (r[1] - r[0])

    width_px = int(cfg.size[0] / cfg.horizontal_scale)
    length_px = int(cfg.size[1] / cfg.horizontal_scale)
    stone_px = int(lerp(cfg.stone_width_range) / cfg.horizontal_scale)
    gap_px = int(lerp(cfg.stone_distance_range) / cfg.horizontal_scale)
    max_height_px = int(lerp(cfg.stone_height_limit) / cfg.vertical_scale)
    holes_px = int(lerp(cfg.holes_depth_range) / cfg.vertical_scale)
    heights = np.arange(-max_height_px, max_height_px + 1) if max_height_px > 0 else np.array([0])

    hf = np.full((width_px, length_px), holes_px)
    if length_px >= width_px:
        start_y = 0
        while start_y < length_px:
            stop_y = min(length_px, start_y + stone_px)
            start_x = np.random.randint(0, stone_px)
            stop_x = max(0, start_x - gap_px)
            if stop_x > 0:
                hf[0:stop_x, start_y:stop_y] = np.random.choice(heights)
            while start_x < width_px:
                stop_x = min(width_px, start_x + stone_px)
                hf[start_x:stop_x, start_y:stop_y] = np.random.choice(heights)
                start_x += stone_px + gap_px
            start_y += stone_px + gap_px
    else:
        start_x = 0
        while start_x < width_px:
            stop_x = min(width_px, start_x + stone_px)
            start_y = np.random.randint(0, stone_px)
            stop_y = max(0, start_y - gap_px)
            if stop_y > 0:
                hf[start_x:stop_x, 0:stop_y] = np.random.choice(heights)
            while start_y < length_px:
                stop_y = min(length_px, start_y + stone_px)
                hf[start_x:stop_x, start_y:stop_y] = np.random.choice(heights)
                start_y += stone_px + gap_px
            start_x += stone_px + gap_px

    _center_square(hf, int(cfg.platform_width / cfg.horizontal_scale))
    return np.rint(hf).astype(np.int16)


@height_field_to_mesh
def pit_gap_terrain(difficulty: float, cfg: terrains_cfg.PitGapTerrainCfg) -> np.ndarray:
    sign = -1 if randint(0, 1) == 0 else 1
    platform_range = cfg.platform_height_range if cfg.platform_height_range is not None else cfg.pit_depth_range
    offset_range = cfg.pit_depth_range if sign < 0 else platform_range
    depth = offset_range[0] + difficulty * (offset_range[1] - offset_range[0])
    gap_width = cfg.gap_width_range[0] + difficulty * (cfg.gap_width_range[1] - cfg.gap_width_range[0])

    width_px = int(cfg.size[0] / cfg.horizontal_scale)
    length_px = int(cfg.size[1] / cfg.horizontal_scale)
    depth_px = int(abs(depth) / cfg.vertical_scale)
    gap_depth_px = int(cfg.gap_depth / cfg.vertical_scale)
    gap_px = max(int(gap_width / cfg.horizontal_scale), 0)
    ground_px = max(int(cfg.ground_width / cfg.horizontal_scale), 1)
    half_pit_px = max(int(0.5 * cfg.pit_width / cfg.horizontal_scale), 1)

    dx = np.abs(np.arange(width_px) - width_px // 2)
    dy = np.abs(np.arange(length_px) - length_px // 2)
    cheb = np.maximum(dx[:, None], dy[None, :])

    hf = np.zeros((width_px, length_px), dtype=float)
    if gap_px > 0:
        d = cheb - half_pit_px
        phase = np.mod(d, ground_px + gap_px)
        hf[(d >= 0) & (phase >= ground_px)] = -gap_depth_px
    hf[cheb < half_pit_px] = sign * depth_px
    return np.rint(hf).astype(np.int16)
