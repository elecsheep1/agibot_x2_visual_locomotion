"""Check WYS bootstrap and live TorchScript predictions on CPU."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import Mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_observations import wys_bootstrap_footholds
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_sampling import wys_footholds_to_base_xyz
from x2_visual_locomotion.tasks.manager_based.locomotion.wys_foot_pred.inference import predict_wys_footholds
from x2_visual_locomotion.tasks.manager_based.locomotion.wys_foot_pred.model import NormalizedFootPredictor
from x2_visual_locomotion.tasks.manager_based.locomotion.wys_foot_pred.state import get_wys_foothold_state
from x2_visual_locomotion.tasks.manager_based.locomotion.wys_foot_pred.supervisor import FootPredictionSupervisor

COLS = [0, 9, 12, 73]


def export(path, bias):
    # A deterministic projection makes swaps and double normalization observable.
    layer = torch.nn.Linear(74, 4)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[range(4), COLS] = 1
        layer.bias.fill_(bias)
    model = NormalizedFootPredictor(layer, torch.ones(74), torch.full((74,), 2.0))
    torch.jit.script(model).save(str(path))


def check(root, n):
    x = torch.arange(n * 74, dtype=torch.float32).reshape(n, 74) / 1000
    compute = Mock(return_value=x)
    env = NS(device="cpu", num_envs=n, _sim_step_counter=0, cfg=NS(log_dir=str(root)),
             observation_manager=NS(compute_group=compute))
    wrapper = NS(unwrapped=env)
    fixed = wys_bootstrap_footholds(env)
    expected = torch.tensor([[0., 0.1, 0., -0.1]]).expand(n, 4)

    def bootstrap():
        torch.testing.assert_close(predict_wys_footholds(wrapper, fixed), expected)
        compute.assert_not_called()
        assert get_wys_foothold_state(env).model is None

    def predict(bias):
        before = env._wys_supervisor.step_count
        result = predict_wys_footholds(wrapper, fixed)
        assert env._wys_supervisor.step_count == before
        compute.assert_called_once_with("system_state", update_history=False)
        compute.reset_mock()
        assert not result.requires_grad and result.shape == (n, 4)
        target = (x[:, COLS] - 1) / 2 + bias
        torch.testing.assert_close(result, target)
        xyz = wys_footholds_to_base_xyz(result)
        torch.testing.assert_close(xyz[:, :, :2], target.reshape(n, 2, 2))
        torch.testing.assert_close(fixed, expected)

    bootstrap()
    sup = env._wys_supervisor = FootPredictionSupervisor(env, num_samples=n * 32)
    sup.step_count = sup.bootstrap_steps + 1
    bootstrap()  # First fit still pending.
    a, b = root / "foot_model_1.pt", root / "foot_model_2.pt"
    export(a, 0.1)
    sup.model_path, sup.model_ready = str(a), True
    sup.step_count = sup.bootstrap_steps - 1
    bootstrap()  # Explicit boundary test with an early model.
    sup.step_count += 1
    env._sim_step_counter += 4
    predict(0.1)
    sup.step_count += 1
    env._sim_step_counter += 4
    x[0].add_(0.25)
    predict(0.1)
    export(b, -0.2)
    sup.model_path = str(b)
    predict(-0.2)
    sup.model_ready = False
    torch.testing.assert_close(predict_wys_footholds(env, fixed), expected)
    compute.assert_not_called()
    sup.model_ready, sup.model_path = True, None
    try:
        predict_wys_footholds(env, fixed)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Missing target path reused the previous model")
    del env._wys_foothold_state
    env._wys_supervisor = FootPredictionSupervisor(env, train=False)
    assert env._wys_supervisor.warm_started and env._wys_supervisor.step_count == 0
    predict(-0.2)
    print(f"WYS prediction OK: N={n}, bootstrap, threshold, current input, refit, missing path, warm start, XYZ")


if __name__ == "__main__":
    torch.set_num_threads(1)
    for size in (1, 64):
        with TemporaryDirectory() as directory:
            check(Path(directory), size)
