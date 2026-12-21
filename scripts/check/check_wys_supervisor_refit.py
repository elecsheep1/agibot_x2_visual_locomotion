"""CPU integration check of two scheduled WYS refits on synthetic X2 trajectories."""
import gc
import math
import weakref
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from check_wys_fpm_trainer import walk
from wys_foot_pred import supervisor, trainer

KEYS = ("system_state", "system_contact", "system_pose")


def check(directory):
    n, k = 80, 241
    histories = [walk(n, seed)[0] for seed in (42, 43)]
    probe = walk(4, 44)[0][0][:, :24].reshape(-1, 74)
    env = NS(cfg=NS(log_dir=directory), num_envs=n, device="cpu", observation_manager=NS())
    sup = supervisor.FootPredictionSupervisor(env, bootstrap_iters=1, refit_iters=12, num_samples=n*k)
    assert (sup.bootstrap_steps, sup.refit_steps, sup.record_steps) == (24, 288, 241)
    windows = [(25, 265), (312, 553)]  # [first record, fit)
    paths = [Path(directory) / f"foot_model_{end//24}.pt" for _, end in windows]
    results, initial, optimizers, refs = [], [], [], []
    original_core = trainer.FootPredictor
    original_adam = torch.optim.Adam

    def track_core(*args, **kwargs):
        core = original_core(*args, **kwargs)
        w = core.net[0].weight.detach().clone()
        initial.append(w)
        def first_forward(model, inputs):
            torch.testing.assert_close(model.net[0].weight, w, rtol=0, atol=0)
            if results:
                assert not torch.equal(w, results[0][0].model.net[0].weight)
                assert not torch.equal(w, initial[0])
            handle.remove()
        handle = core.register_forward_pre_hook(first_forward)
        return core

    def track_adam(*args, **kwargs):
        opt = original_adam(*args, **kwargs)
        assert not opt.state
        optimizers.append(opt)
        return opt

    def audited_fit(state, contact, pose, **kwargs):
        idx = len(results)
        start, end = windows[idx]
        assert sup.step_count == end and sup.buffers is None
        assert sup.model_ready == bool(idx)
        assert sup.model_path == (str(paths[0]) if idx else None)
        assert kwargs["save_path"] == str(paths[idx]) and kwargs["device"] == "cpu"
        for value, source in zip((state, contact, pose), histories[idx]):
            assert value.device.type == "cpu" and value.dtype == torch.float32
            torch.testing.assert_close(value, source[:, :end-start], rtol=0, atol=0)
        model, loss = trainer.fit_foot_predictor(state, contact, pose, **kwargs)
        assert math.isfinite(loss) and len(initial) == len(optimizers) == idx+1
        pairs = n * (end-start-1)
        steps = 25 * math.ceil(int(.8*pairs) / 1024)
        assert {int(v["step"]) for v in optimizers[idx].state.values()} == {steps}
        assert not torch.equal(initial[idx], model.model.net[0].weight)
        results.append((model, loss))
        print(f"Fit {idx+1}: count={end}, frames={end-start}, pairs={pairs}, Adam={steps}, val={loss:.8f}")
        return model, loss

    with patch.object(supervisor, "fit_foot_predictor", audited_fit), \
            patch.object(trainer, "FootPredictor", track_core), \
            patch.object(trainer.torch.optim, "Adam", track_adam), torch.inference_mode():
        for count in range(1, windows[-1][1]+1):
            idx = int(count > windows[0][1])
            start, end = windows[idx]
            env._sim_step_counter = 4 * (count - 1)
            if start <= count < end:
                env.observation_manager._obs_buffer = {
                    name: source[:, count-start] for name, source in zip(KEYS, histories[idx])
                }
                env.observation_manager._obs_buffer["system_reset"] = torch.zeros(n, 1)
            else:
                env.observation_manager._obs_buffer = None
            sup.pre_step(env)
            sup.pre_step(env)
            assert sup.step_count == count
            assert sup.use_bootstrap_footholds() == (count < windows[0][1])
            if start <= count < end:
                for name in KEYS:
                    assert len(sup.buffers[name]) == count-start+1
                    refs.append(weakref.ref(sup.buffers[name][-1]))
            else:
                assert sup.buffers is None
            if count == end:
                gc.collect()
                assert all(ref() is None for ref in refs), "Old recorded tensors still referenced"
                assert sup.model_ready and sup.model_path == str(paths[idx])
                assert supervisor.latest_foot_model(directory) == sup.model_path
                if idx == 0:
                    first_file = paths[0].read_bytes()
                else:
                    assert paths[0].read_bytes() == first_file
    assert len(results) == 2 and optimizers[0] is not optimizers[1]
    assert results[0][0].model is not results[1][0].model
    predictions = []
    with torch.no_grad():
        for path, (model, _) in zip(paths, results):
            loaded = torch.jit.load(str(path), map_location="cpu").eval()
            pred = loaded(probe)
            assert torch.isfinite(pred).all()
            torch.testing.assert_close(pred, model(probe))
            predictions.append(pred)
        assert not torch.equal(predictions[0], predictions[1])
    print("Two independent refits OK: stacking, buffer release, fresh models/Adam, preserved files, TorchScript parity")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(42)
    with TemporaryDirectory() as tmp:
        check(tmp)
