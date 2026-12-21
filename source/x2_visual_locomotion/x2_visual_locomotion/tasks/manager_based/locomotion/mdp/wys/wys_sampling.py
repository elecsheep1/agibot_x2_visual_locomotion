"""Foothold-gated height sampling for Watch Your Step."""

import torch

from x2_visual_locomotion.utils.frame_transforms import (
    points_base_to_world,
    points_world_to_sensor,
    get_map_quat_w,
)

from x2_visual_locomotion.utils.grid_sampling import (
    xy_to_grid,
    make_patch_indices,
    grid_to_flat_indices,
    sample_height_patches,
)


def wys_footholds_to_base_xyz(
    predicted_footholds: torch.Tensor,
) -> torch.Tensor:
    """Lift WYS predicted XY footholds into the 3D base frame."""

    # -- Validate predicted footholds
    if (
        predicted_footholds.ndim != 2
        or predicted_footholds.shape[1] != 4
    ):
        raise ValueError(
            "Expected predicted_footholds with shape [num_envs, 4]."
        )

    # -- Validate floating-point coordinates
    if not predicted_footholds.is_floating_point():
        raise TypeError(
            "Predicted footholds must use a floating-point dtype."
        )

    # -- Reshape predictions into left and right XY coordinates
    num_envs = predicted_footholds.shape[0]

    feet_xy_b = predicted_footholds.reshape(
        num_envs,
        2,
        2,
    )

    # -- Zero-height coordinates in the base frame
    feet_z_b = predicted_footholds.new_zeros(
        (num_envs, 2, 1)
    )

    # -- Construct 3D foothold coordinates
    feet_b = torch.cat(
        (
            feet_xy_b,
            feet_z_b,
        ),
        dim=-1,
    )

    return feet_b


def wys_footholds_to_map_xy(
    predicted_footholds: torch.Tensor,
    root_pos_w: torch.Tensor,
    root_quat_w: torch.Tensor,
    sensor_pos_w: torch.Tensor,
    sensor_quat_w: torch.Tensor,
    *,
    alignment: str = "full",
) -> torch.Tensor:
    """Transform WYS predicted footholds into elevation map XY coordinates."""

    # -- Lift predicted XY coordinates into the base frame
    feet_b = wys_footholds_to_base_xyz(
        predicted_footholds,
    )

    # -- Transform footholds into the world frame
    feet_w = points_base_to_world(
        feet_b,
        root_pos_w,
        root_quat_w,
    )

    # -- Select elevation map orientation
    map_quat_w = get_map_quat_w(
        sensor_quat_w,
        alignment=alignment,
    )

    # -- Transform footholds into the elevation map frame
    feet_m = points_world_to_sensor(
        feet_w,
        sensor_pos_w,
        map_quat_w,
    )

    # -- Extract planar map coordinates
    query_xy = feet_m[..., :2]

    return query_xy


def wys_height_scan(
    height_map: torch.Tensor,
    predicted_footholds: torch.Tensor,
    query_xy: torch.Tensor,
    offsets: torch.Tensor,
    resolution: float,
    *,
    drift: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build foothold-gated height observations for Watch Your Step."""

    # -- Validate height map
    if height_map.ndim != 3:
        raise ValueError(
            "Expected height_map with shape [num_envs, height, width]."
        )

    # -- Validate predicted footholds
    if predicted_footholds.ndim != 2 or predicted_footholds.shape[1] != 4:
        raise ValueError(
            "Expected predicted_footholds with shape [num_envs, 4]."
        )

    # -- Check batch size
    if height_map.shape[0] != predicted_footholds.shape[0]:
        raise ValueError(
            "Height map and predicted footholds must have the same batch size."
        )

    # -- Check device consistency
    if height_map.device != predicted_footholds.device:
        raise ValueError(
            "Height map and predicted footholds must be on the same device."
        )

    # -- Validate map query coordinates
    if query_xy.shape != (height_map.shape[0], 2, 2):
        raise ValueError(
            "Expected query_xy with shape [num_envs, 2, 2]."
        )

    if query_xy.device != height_map.device:
        raise ValueError(
            "Query coordinates and height map must be on the same device."
        )

    if not query_xy.is_floating_point():
        raise TypeError(
            "Query coordinates must use a floating-point dtype."
        )

    # -- Validate map drift
    if drift is not None:

        if drift.shape != (height_map.shape[0], 3):
            raise ValueError(
                "Expected drift with shape [num_envs, 3]."
            )

        if drift.device != height_map.device:
            raise ValueError(
                "Drift and height map must be on the same device."
            )

    # -- Original FPM predictions in the base frame
    num_envs = height_map.shape[0]

    points_xy = predicted_footholds.reshape(
        num_envs,
        2,
        2,
    )

    # -- Apply per-episode planar drift in the map frame
    if drift is not None:
        query_xy = query_xy + drift[:, None, :2]

    # -- Get elevation map dimensions
    map_shape = height_map.shape[-2:]

    # -- Convert predicted footholds to grid coordinates
    centers_xy = xy_to_grid(
        query_xy,
        map_shape=map_shape,
        resolution=resolution,
    )

    # -- Generate local patch coordinates
    patch_indices = make_patch_indices(
        centers_xy,
        offsets,
    )

    # -- Clamp and flatten grid coordinates
    flat_indices = grid_to_flat_indices(
        patch_indices,
        map_shape=map_shape,
    )

    # -- Gather local terrain heights
    height_patches = sample_height_patches(
        height_map,
        flat_indices,
    )

    # -- Apply per-episode vertical drift
    if drift is not None:
        height_patches = (
            height_patches + drift[:, None, 2:3]        # 统一Z偏移量
        )

    # -- Concatenate each foothold with its height patch
    # FPM 向 actor 提供的连续预测坐标保持无地图漂移
    foothold_features = torch.cat(
        (
            points_xy,
            height_patches,
        ),
        dim=-1,
    )

    # -- Flatten foothold features
    height_scan = foothold_features.flatten(start_dim=1)

    return height_scan


def resample_wys_drift(
    drift: torch.Tensor,
    env_ids: torch.Tensor | None = None,
    limit: float = 0.05,
) -> None:
    """Resample per-episode XYZ map drift for selected environments."""

    # -- Validate drift buffer
    if drift.ndim != 2 or drift.shape[1] != 3:
        raise ValueError(
            "Expected drift with shape [num_envs, 3]."
        )
    if not drift.is_floating_point():
        raise TypeError("Drift must use a floating-point dtype.")
    if limit < 0:
        raise ValueError("Drift limit must be non-negative.")

    # -- Resample all environments
    if env_ids is None:
        drift.uniform_(-limit, limit)
        return

    # -- Validate environment indices
    if env_ids.ndim != 1 or env_ids.dtype != torch.long:
        raise ValueError(
            "Expected a one-dimensional torch.long tensor of environment IDs."
        )
    if env_ids.device != drift.device:
        raise ValueError(
            "Environment IDs and drift must be on the same device."
        )
    if env_ids.numel() == 0:
        return

    # -- Generate new drift values
    new_drift = drift.new_empty(
        (env_ids.numel(), 3)
    ).uniform_(-limit, limit)

    # -- Update selected environments
    drift[env_ids] = new_drift