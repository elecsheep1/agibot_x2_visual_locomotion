"""TorchScript loading for WYS foothold prediction."""

from pathlib import Path

import torch

from .state import get_wys_foothold_state


def reload_wys_foot_model(env) -> bool:
    base = getattr(env, "unwrapped", env)

    supervisor = getattr(
        base,
        "_wys_supervisor",
        None,
    )

    if supervisor is None or not supervisor.model_path:
        return False

    state = get_wys_foothold_state(base)

    path = Path(supervisor.model_path)

    stamp = path.stat().st_mtime_ns

    if (
        state.model is not None
        and state.loaded_path == str(path)
        and state.loaded_mtime_ns == stamp
    ):
        return False

    candidate = torch.jit.load(
        str(path),
        map_location=base.device,
    ).eval()

    with torch.inference_mode():
        x = torch.zeros(
            (2, 74),
            device=base.device,
        )

        y = candidate(x)

        if (
            not torch.is_tensor(y)
            or y.shape != (2, 4)
            or y.device != x.device
            or y.dtype != x.dtype
            or not torch.isfinite(y).all()
        ):
            raise ValueError(
                f"Invalid X2 FPM output: {path}"
            )

    if path.stat().st_mtime_ns != stamp:
        raise RuntimeError(
            f"FPM changed during loading: {path}"
        )

    state.model = candidate
    state.loaded_path = str(path)
    state.loaded_mtime_ns = stamp

    state.invalidate_predictions()

    return True


def get_wys_system_state(env) -> torch.Tensor:
    """Read the current X2 state without advancing observation history."""

    # -- Get the underlying Isaac Lab environment
    base = getattr(
        env,
        "unwrapped",
        env,
    )

    # -- Compute the current proprioceptive state
    state = base.observation_manager.compute_group(
        "system_state",
        update_history=False,
    )

    # -- Require concatenated observations
    if not isinstance(state, torch.Tensor):
        raise TypeError(
            "WYS system_state must be a concatenated tensor"
        )

    # -- Validate the X2 FPM input shape
    if state.shape != (base.num_envs, 74):
        raise ValueError(
            f"Invalid WYS system_state shape: {state.shape}"
        )

    return state


def predict_wys_footholds(
    env,
    bootstrap_xy: torch.Tensor,
) -> torch.Tensor:
    """Return base-frame [left_x, left_y, right_x, right_y] per environment."""

    # -- Get the underlying Isaac Lab environment
    base = getattr(
        env,
        "unwrapped",
        env,
    )

    # -- Get the environment-owned supervisor
    supervisor = getattr(
        base,
        "_wys_supervisor",
        None,
    )

    # -- Use fixed footholds during bootstrap
    if supervisor is None or supervisor.use_bootstrap_footholds():
        return bootstrap_xy

    # -- Require a valid model target
    if not supervisor.model_path:
        raise RuntimeError(
            "WYS supervisor requested FPM without a model path"
        )

    # -- Load or refresh the TorchScript model
    reload_wys_foot_model(base)

    # -- Get the environment-owned inference cache
    cache = get_wys_foothold_state(base)

    # -- Get the active inference model
    model = cache.model

    if model is None:
        raise RuntimeError(
            "WYS FPM is not loaded"
        )

    # -- Current simulation step
    step = base._sim_step_counter

    # -- Disable caching when recorder terms are active
    recorder = getattr(
        base,
        "recorder_manager",
        None,
    )

    use_cache = recorder is None or not recorder.active_terms

    # -- Invalidate or reuse cached predictions
    if not use_cache:
        cache.invalidate_predictions()

    elif (
        cache.prediction_step == step
        and cache.predicted_xy is not None
    ):
        return cache.predicted_xy

    # -- Predict footholds from the current system state
    with torch.inference_mode():
        state = get_wys_system_state(base)

        predicted_xy = model(state)

    # -- Validate the predicted foothold coordinates
    if predicted_xy.shape != (base.num_envs, 4):
        raise ValueError(
            f"Invalid WYS prediction shape: {predicted_xy.shape}"
        )

    if supervisor.train:
        supervisor.log_prediction(predicted_xy)

    # -- Cache predictions for the current simulation step
    if use_cache:
        cache.predicted_xy = predicted_xy
        cache.prediction_step = step

    return predicted_xy