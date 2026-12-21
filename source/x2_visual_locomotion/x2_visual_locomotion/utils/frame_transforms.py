"""Batched coordinate transformations for locomotion tasks."""

import torch

import isaaclab.utils.math as math_utils


def points_base_to_world(
    points_b: torch.Tensor,
    root_pos_w: torch.Tensor,
    root_quat_w: torch.Tensor,
) -> torch.Tensor:
    """Transform batched 3D points from the base frame to the world frame."""

    # -- Validate batched 3D points
    if points_b.ndim != 3 or points_b.shape[-1] != 3:
        raise ValueError(
            "Expected points_b with shape [num_envs, num_points, 3]."
        )

    # -- Get batch dimensions
    num_envs, num_points, _ = points_b.shape

    # -- Validate root positions
    if root_pos_w.shape != (num_envs, 3):
        raise ValueError(
            "Expected root_pos_w with shape [num_envs, 3]."
        )

    # -- Validate root orientations
    if root_quat_w.shape != (num_envs, 4):
        raise ValueError(
            "Expected root_quat_w with shape [num_envs, 4]."
        )

    # -- Validate device consistency
    if (
        points_b.device != root_pos_w.device
        or points_b.device != root_quat_w.device
    ):
        raise ValueError(
            "All input tensors must be on the same device."
        )

    # -- Validate floating-point dtype
    if not points_b.is_floating_point():
        raise TypeError(
            "Input points must use a floating-point dtype."
        )

    if (
        points_b.dtype != root_pos_w.dtype
        or points_b.dtype != root_quat_w.dtype
    ):
        raise TypeError(
            "All input tensors must have the same dtype."
        )

    # -- Expand root orientations across query points
    root_quat_w_expanded = root_quat_w.unsqueeze(1).expand(
        -1,
        num_points,
        -1,
    )

    # -- Rotate points from base axes to world axes
    points_rotated = math_utils.quat_apply(
        root_quat_w_expanded,
        points_b,
    )

    # -- Translate points to the world origin
    points_w = points_rotated + root_pos_w.unsqueeze(1)

    return points_w


def points_world_to_sensor(
    points_w: torch.Tensor,
    sensor_pos_w: torch.Tensor,
    sensor_quat_w: torch.Tensor,
) -> torch.Tensor:
    """Transform batched 3D points from the world frame to a sensor frame."""

    # -- Validate batched 3D points
    if points_w.ndim != 3 or points_w.shape[-1] != 3:
        raise ValueError(
            "Expected points_w with shape [num_envs, num_points, 3]."
        )

    # -- Get batch dimensions
    num_envs, num_points, _ = points_w.shape

    # -- Validate sensor positions
    if sensor_pos_w.shape != (num_envs, 3):
        raise ValueError(
            "Expected sensor_pos_w with shape [num_envs, 3]."
        )

    # -- Validate sensor orientations
    if sensor_quat_w.shape != (num_envs, 4):
        raise ValueError(
            "Expected sensor_quat_w with shape [num_envs, 4]."
        )

    # -- Validate device consistency
    if (
        points_w.device != sensor_pos_w.device
        or points_w.device != sensor_quat_w.device
    ):
        raise ValueError(
            "All input tensors must be on the same device."
        )

    # -- Validate floating-point dtype
    if not points_w.is_floating_point():
        raise TypeError(
            "Input points must use a floating-point dtype."
        )

    if (
        points_w.dtype != sensor_pos_w.dtype
        or points_w.dtype != sensor_quat_w.dtype
    ):
        raise TypeError(
            "All input tensors must have the same dtype."
        )

    # -- Express displacements relative to the sensor origin
    points_relative_w = points_w - sensor_pos_w.unsqueeze(1)

    # -- Expand sensor orientations across query points
    sensor_quat_w_expanded = sensor_quat_w.unsqueeze(1).expand(
        -1,
        num_points,
        -1,
    )

    # -- Rotate world-frame displacements into sensor axes
    points_s = math_utils.quat_apply_inverse(
        sensor_quat_w_expanded,
        points_relative_w,
    )

    return points_s


def get_map_quat_w(
    sensor_quat_w: torch.Tensor,
    alignment: str = "full",
) -> torch.Tensor:
    """Return the map orientation in the world frame."""

    # -- Validate sensor orientations
    if sensor_quat_w.ndim != 2 or sensor_quat_w.shape[1] != 4:
        raise ValueError(
            "Expected sensor_quat_w with shape [num_envs, 4]."
        )

    # -- Validate floating-point dtype
    if not sensor_quat_w.is_floating_point():
        raise TypeError(
            "Sensor orientations must use a floating-point dtype."
        )

    # -- Full sensor orientation
    if alignment == "full":
        return sensor_quat_w

    # -- Gravity-aligned map orientation
    if alignment == "yaw":
        return math_utils.yaw_quat(sensor_quat_w)

    # -- Reject unsupported alignment modes
    raise ValueError(
        f"Unsupported map alignment: {alignment}. "
        "Expected 'full' or 'yaw'."
    )