"""Exercise WYS TorchScript reloads on CPU without starting Isaac Sim."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/x2_visual_locomotion/x2_visual_locomotion/tasks/manager_based/locomotion"))

from wys_foot_pred.inference import reload_wys_foot_model
from wys_foot_pred.model import FootPredictor, NormalizedFootPredictor
from wys_foot_pred.state import get_wys_foothold_state
from wys_foot_pred.supervisor import FootPredictionSupervisor


def export(path, value, stamp, inputs=74, outputs=4):
    net = FootPredictor(inputs, outputs)
    with torch.no_grad():
        net.net[-1].weight.zero_()
        net.net[-1].bias.fill_(value)
    model = NormalizedFootPredictor(net, torch.zeros(inputs), torch.ones(inputs))
    torch.jit.script(model).save(str(path))
    os.utime(path, ns=(stamp, stamp))


def main(root):
    env = SimpleNamespace(device="cpu", num_envs=64, cfg=SimpleNamespace(log_dir=str(root)))
    wrapper = SimpleNamespace(unwrapped=env)
    assert reload_wys_foot_model(wrapper) is False
    sup = env._wys_supervisor = FootPredictionSupervisor(env, train=False)
    state = get_wys_foothold_state(env)
    assert reload_wys_foot_model(env) is False and state.model is None
    a, b = root / "foot_model_1.pt", root / "foot_model_2.pt"
    tick = 1700000000000000000

    def check(path, value):
        assert reload_wys_foot_model(wrapper) is True
        assert state.loaded_path == str(path) and state.loaded_mtime_ns == path.stat().st_mtime_ns
        assert state.prediction_step is None and state.predicted_xy is None
        assert not state.model.training
        with torch.inference_mode():
            for n in (1, 64):
                torch.testing.assert_close(state.model(torch.randn(n, 74)), torch.full((n, 4), float(value)))
        state.predicted_xy = torch.full((64, 2, 2), float(value))
        state.prediction_step = 17

    export(a, 1, tick)
    sup.model_path, sup.model_ready = str(a), True
    with patch.object(torch.jit, "load", wraps=torch.jit.load) as load:
        check(a, 1)
        cached = state.predicted_xy
        assert reload_wys_foot_model(env) is False and load.call_count == 1
        assert state.predicted_xy is cached and state.prediction_step == 17
    export(a, 2, tick + 1_000_000_000)
    check(a, 2)
    export(b, 3, tick)
    sup.model_path = str(b)
    check(b, 3)
    old, cached = state.model, state.predicted_xy
    bad = root / "bad.pt"
    sup.model_path = str(bad)

    def reject(error):
        try:
            reload_wys_foot_model(env)
        except error:
            pass
        else:
            raise AssertionError("Invalid model was accepted")
        assert state.model is old and state.loaded_path == str(b) and state.loaded_mtime_ns == tick
        assert state.predicted_xy is cached and state.prediction_step == 17

    reject(FileNotFoundError)
    bad.write_bytes(b"invalid")
    reject(RuntimeError)
    export(bad, 0, tick, inputs=73)
    reject(RuntimeError)
    export(bad, 0, tick, outputs=5)
    reject(ValueError)
    export(bad, float("nan"), tick)
    reject(ValueError)
    export(bad, 4, tick)
    with patch.object(Path, "stat", side_effect=[SimpleNamespace(st_mtime_ns=tick),
                                                SimpleNamespace(st_mtime_ns=tick + 1)]):
        reject(RuntimeError)
    check(bad, 4)
    print("WYS FPM reload OK: bootstrap, first load, reuse, overwrite, path switch, 6 failures, retry")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with TemporaryDirectory() as directory:
        main(Path(directory))
