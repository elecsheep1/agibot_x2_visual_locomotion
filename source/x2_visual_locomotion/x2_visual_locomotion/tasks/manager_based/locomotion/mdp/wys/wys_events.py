"""Randomization events and gravity assistance for Watch Your Step."""

import torch
import warp as wp

from ...wys_foot_pred.state import get_wys_foothold_state
from .wys_sampling import resample_wys_drift


def get_wys_drift(env) -> torch.Tensor:
    """Return the per-environment WYS map drift buffer."""

    # -- Get existing drift buffer
    drift = getattr(
        env,
        "_wys_drift",
        None,
    )

    # -- Initialize the drift buffer on first access
    if drift is None:

        with torch.inference_mode(False):
            drift = torch.zeros(
                (env.num_envs, 3),
                dtype=torch.float32,
                device=env.device,
            )

        env._wys_drift = drift

    return drift


def reset_wys_drift(
    env,
    env_ids: torch.Tensor | slice | None,
    limit: float = 0.05,
) -> None:
    """Resample WYS map drift for environments starting a new episode."""

    # -- Get shared drift buffer
    drift = get_wys_drift(env)

    # -- Normalize environment indices
    if isinstance(env_ids, slice):

        if env_ids == slice(None):
            env_ids = None

        else:
            env_ids = torch.arange(
                env.num_envs,
                device=env.device,
                dtype=torch.long,
            )[env_ids]

    elif env_ids is not None:
        env_ids = torch.as_tensor(
            env_ids,
            device=env.device,
            dtype=torch.long,
        )

    # -- Resample per-episode XYZ drift
    resample_wys_drift(
        drift=drift,
        env_ids=env_ids,
        limit=limit,
    )


def reset_wys_prediction_cache(
    env,
    env_ids: torch.Tensor | slice | None,
) -> None:
    """Invalidate the batched prediction on full or partial reset."""

    # -- Get the environment-owned inference cache
    cache = get_wys_foothold_state(env)

    # -- Clear predictions while preserving the loaded model
    cache.invalidate_predictions()


def wys_assist_fraction(
    levels: torch.Tensor,
    init_offset: float,
    cutoff_level: float,
) -> torch.Tensor:
    """Compute the WYS gravity assistance fraction.

    Args:
        levels: Terrain curriculum levels.
        init_offset: Initial retained gravity fraction.
        cutoff_level: Curriculum level at which assistance ends.

    Returns:
        Gravity assistance fractions with the same shape as levels.
    """

    # -- Maximum gravity assistance
    max_assist = 1.0 - float(init_offset)

    # -- Linearly reduce assistance with terrain difficulty
    alpha = max_assist * (
        1.0 - levels.float() / float(cutoff_level)
    )

    # -- Clamp assistance to the valid range
    return torch.clamp(
        alpha,
        min=0.0,
        max=max_assist,
    )


def _wys_terrain_levels(
    env,
    env_ids: torch.Tensor,
) -> torch.Tensor:
    """Get shared curriculum levels or per-environment fallback levels."""

    # -- Get shared terrain curriculum level
    shared = env.curriculum_manager._curriculum_state.get(
        "terrain_levels",
        None,
    )

    # -- Fall back to individual terrain levels
    if shared is None:
        return env.scene.terrain.terrain_levels[env_ids].to(
            env.device
        )

    # -- Convert the shared level to a scalar tensor
    shared_level = torch.as_tensor(
        shared,
        dtype=torch.float32,
        device=env.device,
    ).reshape(())

    # -- Share the same curriculum level across selected environments
    return shared_level.expand(len(env_ids))


def wys_apply_gravity_compensation(
    env,
    env_ids: torch.Tensor | None,
    asset_cfg,
    init_offset: float = 0.5,
    cutoff_level: float = 4.0,
):
    """Apply world-frame gravity assistance to the X2 torso."""

        # -- Get robot articulation
    robot = env.scene[asset_cfg.name]

    # -- Gravity assistance targets the torso only
    if len(asset_cfg.body_ids) != 1:
        raise ValueError(
            "Expected one torso body for WYS gravity assistance."
        )

    # -- Resolve environment indices
    if env_ids is None:
        env_ids = torch.arange(
            env.num_envs,
            device=env.device,
        )

    if env_ids.numel() == 0:
        return

    # -- Get current terrain curriculum levels
    levels = _wys_terrain_levels(
        env,
        env_ids,
    )

    # -- Compute gravity assistance fractions
    alpha = wys_assist_fraction(
        levels,
        init_offset,
        cutoff_level,
    )

    # -- Compute total robot mass
    mass = robot.data.body_mass.torch.sum(
        dim=1
    )[env_ids]

    # -- Construct upward forces in the world frame
    forces_w = mass.new_zeros(
        (len(env_ids), 1, 3)
    )

    forces_w[:, 0, 2] = (
        alpha
        * mass
        * abs(env.sim.cfg.gravity[2])
    )

    # -- Get persistent wrench composer
    composer = robot.permanent_wrench_composer

    # -- Resolve torso body index
    torso_id = asset_cfg.body_ids[0]

    # -- Read current world-frame force at torso CoM
    current_w = wp.to_torch(
        composer.global_force_at_com_w
    )[env_ids, torso_id, :]

    # -- Update gravity assistance without clearing other wrenches
    composer.add_forces_and_torques_index(
        forces=forces_w - current_w.unsqueeze(1),
        body_ids=asset_cfg.body_ids,
        env_ids=env_ids,
        is_global=True,
    )


def wys_gravity_offset_level(
    env,
    env_ids: torch.Tensor,
    init_offset: float = 0.5,
    cutoff_level: float = 4.0,
) -> torch.Tensor:
    """Return the mean WYS gravity assistance fraction."""

    # -- Get all environment indices
    ids = torch.arange(
        env.num_envs,
        device=env.device,
    )

    # -- Get current terrain curriculum levels
    levels = _wys_terrain_levels(
        env,
        ids,
    )

    # -- Compute gravity assistance fractions
    alpha = wys_assist_fraction(
        levels,
        init_offset,
        cutoff_level,
    )

    # -- Return the mean assistance fraction
    return alpha.mean().unsqueeze(0)