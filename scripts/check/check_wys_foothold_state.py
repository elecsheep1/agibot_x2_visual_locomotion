"""CPU-only 6.9.1 checks for per-environment WYS inference state."""
import gc
import sys
import weakref
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_events import (
    get_wys_drift, reset_wys_drift,
)
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_observations import (
    get_wys_patch_offsets, wys_bootstrap_footholds,
)
from x2_visual_locomotion.tasks.manager_based.locomotion.wys_foot_pred.supervisor import FootPredictionSupervisor


def check(directory):
    from x2_visual_locomotion.tasks.manager_based.locomotion.wys_foot_pred.state import (
        WYSFootholdState, get_wys_foothold_state,
    )

    def make(n):
        return NS(num_envs=n, device="cpu", cfg=NS(log_dir=directory), _sim_step_counter=0)

    a, b = make(4), make(4)
    wrapper = NS(unwrapped=a)
    with torch.inference_mode():
        state = get_wys_foothold_state(wrapper)
    assert isinstance(state, WYSFootholdState)
    assert state is a._wys_foothold_state is get_wys_foothold_state(a)
    assert "_wys_foothold_state" not in vars(wrapper)
    assert not hasattr(a, "_wys_supervisor")
    other = get_wys_foothold_state(b)
    assert state is not other
    assert state.model is state.loaded_path is state.loaded_mtime_ns is None
    assert state.predicted_xy is state.prediction_step is None
    print("Lazy initialization, raw/wrapped identity and same-size environment isolation OK")

    # Attach a real supervisor only for this test. The state getter must not create or advance it.
    sup = a._wys_supervisor = FootPredictionSupervisor(a, num_samples=16)
    sup.pre_step(a)
    count = sup.step_count
    drift = get_wys_drift(a)
    anchors = wys_bootstrap_footholds(a)
    offsets = get_wys_patch_offsets(a)
    model = torch.jit.script(torch.nn.Linear(74, 4)).eval()
    state.model = model
    state.loaded_path = "foot_model_2.pt"
    state.loaded_mtime_ns = 123456
    sup.model_path = "foot_model_5.pt"
    with torch.inference_mode():
        state.predicted_xy = model(torch.zeros(a.num_envs, 74))
    state.prediction_step = 0
    assert get_wys_foothold_state(wrapper).predicted_xy.shape == (4, 4)
    assert other.model is other.loaded_path is other.loaded_mtime_ns is None
    assert other.predicted_xy is other.prediction_step is None
    print("TorchScript state, prediction shape and independent requested/loaded paths OK")

    # Explicit invalidation only. Automatic reset wiring belongs to later integration.
    old = weakref.ref(state.predicted_xy)
    reset_wys_drift(a, [1, 3])
    state.invalidate_predictions()
    state.invalidate_predictions()
    gc.collect()
    assert old() is None
    assert state.prediction_step is None and state.predicted_xy is None
    assert state.model is model and state.loaded_path == "foot_model_2.pt"
    assert state.loaded_mtime_ns == 123456
    assert a._wys_supervisor is sup and sup.step_count == count
    assert sup.model_path == "foot_model_5.pt"
    assert get_wys_drift(a) is drift and (drift[[0, 2]] == 0).all()
    assert wys_bootstrap_footholds(a) is anchors and get_wys_patch_offsets(a) is offsets
    print("Explicit invalidation preserves model, supervisor, drift, anchors and offsets OK")

    ref = weakref.ref(state)
    del state, a, wrapper
    gc.collect()
    assert ref() is None, "State still held after environment disposal"
    fresh = get_wys_foothold_state(make(1))
    assert fresh.model is None and fresh.predicted_xy is None
    assert get_wys_foothold_state(b) is other
    print("Environment disposal and single-environment recreation OK")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(42)
    with TemporaryDirectory() as tmp:
        check(tmp)
