"""Symmetry utilities for Watch Your Step observations."""

import torch
from tensordict import TensorDict

from ..symmetry import (
    mirror_joints,
    mirror_proprioception,
)


# -- Foothold scan dimensions
_NUM_FEET = 2
_FOOTHOLD_XY_DIM = 2
_PATCH_SIZE = 7

_FOOT_FEATURE_DIM = _FOOTHOLD_XY_DIM + _PATCH_SIZE ** 2
_FOOTHOLD_SCAN_DIM = _NUM_FEET * _FOOT_FEATURE_DIM


# -- Sagittal reflection of foothold coordinates
_FOOTHOLD_XY_SIGN = (1.0, -1.0)


# -- Shared actor and critic observation terms
_COMMON_TERMS = (
    "base_lin_vel",
    "base_ang_vel",
    "projected_gravity",
    "velocity_commands",
    "joint_pos",
    "joint_vel",
    "actions",
)


# -- Expected observation group layouts
_GROUP_TERMS = {
    "policy": _COMMON_TERMS + (
        "foothold_scan",
    ),
    "critic": _COMMON_TERMS + (
        "height_scan",
        "foothold_scan",
    ),
}


def wys_mirror_foothold_scan(x: torch.Tensor) -> torch.Tensor:
    """Mirror the 102D WYS foothold scan.

    Args:
        x: Foothold scan with shape (..., 102).

    Returns:
        Mirrored scan with the same shape, dtype and device.
    """

    # -- Validate foothold scan dimension
    if x.ndim == 0 or x.shape[-1] != _FOOTHOLD_SCAN_DIM:
        raise ValueError(
            f"Expected foothold scan with shape "
            f"(..., {_FOOTHOLD_SCAN_DIM}), got {tuple(x.shape)}."
        )

    # -- Restore left and right foot features
    feet = x.unflatten(
        -1,
        (_NUM_FEET, _FOOT_FEATURE_DIM),
    )

    # -- Swap left and right feet
    feet = feet.flip(dims=(-2,))

    # -- Mirror foothold XY coordinates
    xy_signs = x.new_tensor(_FOOTHOLD_XY_SIGN)

    mirrored_xy = feet[..., :_FOOTHOLD_XY_DIM] * xy_signs

    # -- Extract local height patches
    patches = feet[..., _FOOTHOLD_XY_DIM:]

    # -- Restore official patch layout (..., feet, x, y)
    patches = patches.unflatten(
        -1,
        (_PATCH_SIZE, _PATCH_SIZE),
    )

    # -- Reflect patches along the lateral Y axis
    mirrored_patches = patches.flip(dims=(-1,))

    # -- Flatten each mirrored patch
    mirrored_patches = mirrored_patches.flatten(start_dim=-2)

    # -- Concatenate mirrored foothold features
    mirrored_feet = torch.cat(
        (
            mirrored_xy,
            mirrored_patches,
        ),
        dim=-1,
    )

    # -- Restore flattened foothold scan
    return mirrored_feet.flatten(start_dim=-2)


def wys_mirror_height_scan(
    x: torch.Tensor,
    *,
    pattern,
) -> torch.Tensor:
    """Mirror the WYS critic elevation map.

    Args:
        x: Flattened height scan with shape (..., ny * nx).
        pattern: RayCaster grid pattern configuration.

    Returns:
        Mirrored height scan with the original shape.
    """

    # -- Validate official grid ordering
    if pattern.ordering != "xy":
        raise ValueError(
            f"Expected grid ordering 'xy', "
            f"got '{pattern.ordering}'."
        )

    # -- Compute elevation map dimensions
    nx = round(pattern.size[0] / pattern.resolution) + 1
    ny = round(pattern.size[1] / pattern.resolution) + 1

    # -- Validate height scan dimension
    if x.ndim == 0 or x.shape[-1] != nx * ny:
        raise ValueError(
            f"Expected height scan with shape "
            f"(..., {nx * ny}), got {tuple(x.shape)}."
        )

    # -- Restore elevation map layout (..., y, x)
    height_map = x.unflatten(
        -1,
        (ny, nx),
    )

    # -- Reflect elevation map along the lateral Y axis
    mirrored_map = height_map.flip(dims=(-2,))

    # -- Restore flattened height scan
    return mirrored_map.flatten(start_dim=-2)


def wys_mirror_group(
    env,
    x: torch.Tensor,
    group: str,
) -> torch.Tensor:
    """Mirror a complete WYS actor or critic observation group.

    Args:
        env: Unwrapped Isaac Lab environment.
        x: Observation tensor with shape (..., obs_dim).
        group: Observation group name, either "policy" or "critic".

    Returns:
        Mirrored observations with the original shape.
    """

    # -- Validate observation group
    if group not in _GROUP_TERMS:
        raise ValueError(
            f"Unsupported WYS observation group: {group}"
        )

    # -- Get observation manager
    manager = env.observation_manager

    # -- Validate registered observation order
    terms = tuple(manager.active_terms[group])

    if terms != _GROUP_TERMS[group]:
        raise ValueError(
            f"Unexpected observation terms for '{group}'. "
            f"Expected {_GROUP_TERMS[group]}, got {terms}."
        )

    # -- Get registered observation dimensions
    term_dims = manager.group_obs_term_dim[group]

    proprio_dim = sum(
        shape[0] for shape in term_dims[:6]
    )

    action_dim = term_dims[6][0]
    foothold_dim = term_dims[-1][0]

    # -- Only the critic receives the full elevation map
    height_dim = (
        term_dims[7][0]
        if group == "critic"
        else 0
    )

    # -- Validate total observation dimension
    obs_dim = (
        proprio_dim
        + action_dim
        + height_dim
        + foothold_dim
    )

    if x.ndim == 0 or x.shape[-1] != obs_dim:
        raise ValueError(
            f"Expected '{group}' observations with shape "
            f"(..., {obs_dim}), got {tuple(x.shape)}."
        )

    # -- Split observation group
    proprio, actions, heights, footholds = torch.split(
        x,
        (
            proprio_dim,
            action_dim,
            height_dim,
            foothold_dim,
        ),
        dim=-1,
    )

    # -- Mirror proprioceptive state
    mirrored_proprio = mirror_proprioception(proprio)

    # -- Mirror previous actions
    mirrored_actions = mirror_joints(actions)

    # -- Mirror foothold scan
    mirrored_footholds = wys_mirror_foothold_scan(
        footholds
    )

    # -- Mirror critic elevation map
    if group == "critic":
        pattern = env.scene["height_scanner"].cfg.pattern_cfg

        mirrored_heights = wys_mirror_height_scan(
            heights,
            pattern=pattern,
        )
    else:
        mirrored_heights = heights

    # -- Restore the original observation layout
    return torch.cat(
        (
            mirrored_proprio,
            mirrored_actions,
            mirrored_heights,
            mirrored_footholds,
        ),
        dim=-1,
    )


def wys_symmetry_augmentation(
    env,
    obs: TensorDict | None,
    actions: torch.Tensor | None = None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Augment WYS observations and actions using sagittal symmetry.

    Args:
        env: RSL-RL wrapped Isaac Lab environment.
        obs: Observation mini-batch or None.
        actions: Action mini-batch or None.

    Returns:
        Augmented observations and actions, original samples first.
    """

    # -- Unwrap Isaac Lab environment
    env = env.unwrapped

    # -- Augment policy actions
    if actions is not None:
        mirrored_actions = mirror_joints(actions)

        actions_aug = torch.cat(
            (
                actions,
                mirrored_actions,
            ),
            dim=0,
        )
    else:
        actions_aug = None

    # -- Actions-only augmentation
    if obs is None:
        return None, actions_aug

    # -- Get original mini-batch size
    batch_size = obs.batch_size[0]

    # -- Collect augmented observation groups
    augmented_obs = {}

    for group, tensor in obs.items():

        # -- Mirror actor and critic observations
        if group in _GROUP_TERMS:
            mirrored = wys_mirror_group(
                env,
                tensor,
                group,
            )
        else:
            mirrored = tensor

        # -- Original samples first, mirrored samples second
        augmented_obs[group] = torch.cat(
            (
                tensor,
                mirrored,
            ),
            dim=0,
        )

    # -- Build augmented TensorDict
    obs_aug = TensorDict(
        augmented_obs,
        batch_size=[2 * batch_size],
        device=obs.device,
    )

    return obs_aug, actions_aug