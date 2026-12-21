"""Grid sampling utilities for robot-centric elevation maps."""

import torch


def xy_to_grid(
    points_xy: torch.Tensor,
    map_shape: tuple[int, int],
    resolution: float,
) -> torch.Tensor:
    """Convert metric XY coordinates to centered grid indices."""

    # -- Map dimensions
    ny, nx = map_shape

    if resolution <= 0:
        raise ValueError("Resolution must be positive.")
    if nx <= 0 or ny <= 0 or nx % 2 == 0 or ny % 2 == 0:
        raise ValueError("Map dimensions must be positive and odd.")
    if points_xy.shape[-1] != 2:
        raise ValueError("Expected XY coordinates in the last dimension.")

    # -- Grid center in XY order
    center_xy = torch.tensor(
        [nx // 2, ny // 2],
        dtype=torch.long,
        device=points_xy.device,
    )

    # -- Convert meters to grid offsets
    grid_offsets = torch.round(
        points_xy / resolution
    ).long()

    # -- Convert offsets to absolute grid indices
    grid_xy = grid_offsets + center_xy

    return grid_xy


def make_patch_offsets(
    patch_size: int,
    device: torch.device | str,
    *,
    ordering: str,
) -> torch.Tensor:
    """Generate centered XY offsets for a square grid patch."""

    # -- Validate patch size
    if patch_size <= 0 or patch_size % 2 == 0:
        raise ValueError("Patch size must be positive and odd.")

    # -- Patch radius in grid cells
    radius = patch_size // 2

    # -- Generate one-dimensional offsets
    axis = torch.arange(
        -radius,
        radius + 1,
        dtype=torch.long,
        device=device,
    )

    # -- Generate 2D offset grids
    if ordering == "xy":
        dy, dx = torch.meshgrid(
            axis,
            axis,
            indexing="ij",
        )

    elif ordering == "yx":
        dx, dy = torch.meshgrid(
            axis,
            axis,
            indexing="ij",
        )

    else:
        raise ValueError(
            f"Unsupported patch ordering: {ordering}. "
            "Expected 'xy' or 'yx'."
        )

    # -- Stack offsets in XY order
    offsets = torch.stack(
        (dx, dy),
        dim=-1,
    )

    # -- Flatten patch offsets
    return offsets.reshape(-1, 2)


def make_patch_indices(
    centers_xy: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    """Generate batched XY grid indices for local patches."""

    # -- Validate center coordinates
    if centers_xy.ndim != 3 or centers_xy.shape[-1] != 2:
        raise ValueError(
            "Expected centers_xy with shape [num_envs, num_points, 2]."
        )

    # -- Validate patch offsets
    if offsets.ndim != 2 or offsets.shape[-1] != 2:
        raise ValueError(
            "Expected offsets with shape [num_offsets, 2]."
        )

    # -- Check device consistency
    if centers_xy.device != offsets.device:
        raise ValueError(
            "Centers and offsets must be on the same device."
        )

    # -- Check index dtype
    if centers_xy.dtype != torch.long or offsets.dtype != torch.long:
        raise TypeError(
            "Centers and offsets must use torch.long."
        )

    # -- Add patch sampling dimension
    centers_xy = centers_xy.unsqueeze(-2)

    # -- Broadcast offsets across environments and query points
    patch_indices = centers_xy + offsets

    return patch_indices


def grid_to_flat_indices(
    grid_xy: torch.Tensor,
    map_shape: tuple[int, int],
) -> torch.Tensor:
    """Clamp XY grid coordinates and convert them to flat indices."""

    # -- Map dimensions
    ny, nx = map_shape

    # -- Validate map dimensions
    if nx <= 0 or ny <= 0:
        raise ValueError("Map dimensions must be positive.")

    # -- Validate grid coordinates
    if grid_xy.ndim < 1 or grid_xy.shape[-1] != 2:
        raise ValueError(
            "Expected XY coordinates in the last dimension."
        )

    # -- Validate index dtype
    if grid_xy.dtype != torch.long:
        raise TypeError(
            "Grid coordinates must use torch.long."
        )

    # -- Separate X and Y coordinates
    x, y = grid_xy.unbind(dim=-1)

    # -- Clamp coordinates to map boundaries
    x = x.clamp(0, nx - 1)

    y = y.clamp(0, ny - 1)

    # -- Convert XY coordinates to flat indices
    flat_indices = y * nx + x

    return flat_indices


def sample_height_patches(
    height_map: torch.Tensor,
    flat_indices: torch.Tensor,
) -> torch.Tensor:
    """Gather local height patches from batched elevation maps."""

    # -- Validate elevation map
    if height_map.ndim != 3:
        raise ValueError(
            "Expected height_map with shape [num_envs, height, width]."
        )

    # -- Validate patch indices
    if flat_indices.ndim != 3:
        raise ValueError(
            "Expected flat_indices with shape "
            "[num_envs, num_points, num_offsets]."
        )

    # -- Check batch size
    if height_map.shape[0] != flat_indices.shape[0]:
        raise ValueError(
            "Height map and indices must have the same batch size."
        )

    # -- Check device consistency
    if height_map.device != flat_indices.device:
        raise ValueError(
            "Height map and indices must be on the same device."
        )

    # -- Check index dtype
    if flat_indices.dtype != torch.long:
        raise TypeError(
            "Flat indices must use torch.long."
        )

    # -- Flatten elevation maps
    height_map_flat = height_map.flatten(start_dim=1)

    # -- Flatten patch indices
    indices_flat = flat_indices.flatten(start_dim=1)

    # -- Gather terrain heights
    heights = torch.gather(
        height_map_flat,
        dim=1,
        index=indices_flat,
    )

    # -- Restore patch dimensions
    height_patches = heights.reshape_as(flat_indices)

    return height_patches