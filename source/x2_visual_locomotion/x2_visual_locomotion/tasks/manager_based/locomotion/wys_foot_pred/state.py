"""Per-environment inference state for Watch Your Step."""

from dataclasses import dataclass

import torch


@dataclass(eq=False)
class WYSFootholdState:
    """Loaded FPM and shared predictions for one vectorized environment."""

    # -- Loaded TorchScript foot prediction model
    model: torch.jit.ScriptModule | None = None

    # -- Loaded model file information
    loaded_path: str | None = None
    loaded_mtime_ns: int | None = None

    # -- Cached foothold predictions
    predicted_xy: torch.Tensor | None = None

    # -- Simulation step associated with cached predictions
    prediction_step: int | None = None

    def invalidate_predictions(self) -> None:
        """Clear cached foothold predictions."""

        self.predicted_xy = None
        self.prediction_step = None


def get_wys_foothold_state(env) -> WYSFootholdState:
    """Return the state owned by the unwrapped environment."""

    # -- Get the underlying Isaac Lab environment
    base = getattr(
        env,
        "unwrapped",
        env,
    )

    # -- Get existing foothold inference state
    state = getattr(
        base,
        "_wys_foothold_state",
        None,
    )

    # -- Initialize state on first access
    if state is None:

        state = WYSFootholdState()

        base._wys_foothold_state = state

    return state