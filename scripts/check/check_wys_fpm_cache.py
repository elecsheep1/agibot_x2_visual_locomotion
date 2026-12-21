"""WYS 6.9.7 CPU checks: real scan pipeline and an instrumented model."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import torch
from isaaclab_tasks.utils import load_cfg_from_registry

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/x2_visual_locomotion"))
import check_wys_fpm_scan as scan
from x2_visual_locomotion.tasks.manager_based.locomotion.wys_foot_pred import inference
from x2_visual_locomotion.tasks.manager_based.locomotion.wys_foot_pred.state import get_wys_foothold_state


def check(root):
    cfg = load_cfg_from_registry(scan.WYS_TASK, "env_cfg_entry_point")
    cfg.validate()
    event = cfg.events.wys_prediction_cache
    assert event.mode == "reset" and not event.params
    x = torch.arange(148, dtype=torch.float32).reshape(2, 74) / 100
    compute = Mock(return_value=x)
    env = NS(device="cpu", num_envs=2, _sim_step_counter=0, cfg=NS(log_dir=str(root)),
             observation_manager=NS(compute_group=compute), recorder_manager=NS(active_terms=[]))
    fixed = torch.zeros(2, 4)
    path = root / "foot_model_1.pt"
    scan.export(path, 0.)
    env._wys_supervisor = scan.supervisor.FootPredictionSupervisor(env, train=False)
    cache = get_wys_foothold_state(env)
    inference.reload_wys_foot_model(env)
    model = cache.model = Mock(wraps=cache.model)

    def read(count, wrapped=False):
        result = inference.predict_wys_footholds(NS(unwrapped=env) if wrapped else env, fixed)
        torch.testing.assert_close(result, x[:, :4])
        assert model.call_count == compute.call_count == count, (model.call_count, compute.call_count, count)
        return result

    first = read(1)
    assert read(1, True) is first
    assert cache.prediction_step == 0
    env._sim_step_counter += 4
    x.add_(.1)
    read(2)
    for count, ids in [(3, torch.tensor([0])), (4, None)]:
        x[0 if ids is not None else slice(None)] += .2
        event.func(env, ids)
        assert cache.prediction_step is cache.predicted_xy is None and cache.model is model
        fresh = read(count)
        assert read(count, True) is fresh
    env.recorder_manager.active_terms = ["record"]
    read(5)
    x.add_(.1)
    read(6)
    env.recorder_manager.active_terms = []
    read(7)
    read(7)
    other = root / "foot_model_2.pt"
    scan.export(other, .25)
    env._wys_supervisor.model_path = str(other)
    updated = inference.predict_wys_footholds(env, fixed)
    torch.testing.assert_close(updated, x[:, :4] + .25)
    assert compute.call_count == 8 and cache.model is not model
    assert inference.predict_wys_footholds(env, fixed) is updated
    print("WYS cache OK: forward counts, next step, partial/full reset, recorder, same-step reload")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        with patch.object(inference, "get_wys_system_state", wraps=inference.get_wys_system_state) as reads:
            scan.main(Path(tmp))
            # Two model publications and two subsequent states. Both groups share each input.
            assert reads.call_count == 4, reads.call_count
        print("WYS scan OK: 4 FPM input reads for 4 actor/critic pairs")
    with TemporaryDirectory() as tmp:
        check(Path(tmp))
