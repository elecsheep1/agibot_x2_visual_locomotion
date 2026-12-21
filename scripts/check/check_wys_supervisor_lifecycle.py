"""Check the WYS supervisor using CPU fixtures and Isaac Lab's real compute loop."""
import argparse
import importlib.util
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

import torch
from isaaclab.managers import ObservationManager
from isaaclab_tasks.utils import load_cfg_from_registry

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import WYS_TASK

FPM = ROOT / "source/x2_visual_locomotion/x2_visual_locomotion/tasks/manager_based/locomotion/wys_foot_pred"
sys.path.insert(0, str(FPM.parent))
WIDTHS = {"system_state": 74, "system_contact": 2, "system_pose": 27, "system_reset": 1}


def load_source(path):
    spec = importlib.util.spec_from_file_location("wys_foot_pred.supervisor", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def schedule(module, directory, steps):
    env = NS(cfg=NS(log_dir=directory), device="cpu", num_envs=4096)
    sup = module.FootPredictionSupervisor(env)
    assert sup.num_steps_per_iter == steps == 24
    assert sup.bootstrap_steps == sup.refit_steps == 12000 and sup.record_steps == 123
    frames, windows = [], []

    def fit():
        windows.append((frames[0], frames[-1], len(frames), sup.step_count))
        frames.clear()
        sup.buffers = None

    # Count timestamps only. Avoid allocating a 4096-env data buffer.
    sup._record = lambda env: frames.append(sup.step_count)
    sup._refit = fit
    for count in range(1, 24124):
        env._sim_step_counter = 4 * (count - 1)
        sup.pre_step(env)
        sup.pre_step(env)
        assert sup.step_count == count
    assert windows == [(12001, 12122, 122, 12123), (24000, 24122, 123, 24123)]
    print("4096 env schedule (first, last, frames, fit):", windows)
    env.num_envs = 32
    try:
        small = module.FootPredictionSupervisor(env)
    except ValueError as exc:
        print("32 env default schedule rejected:", exc)
    else:
        # Reproduce the original upstream behavior for comparison.
        assert small.record_steps >= small.refit_steps
        print("32 env default schedule unreachable:", small.record_steps, ">=", small.refit_steps)


def lifecycle(module, directory, decimation):
    env = NS(cfg=NS(log_dir=directory), device="cpu", num_envs=4, _sim_step_counter=0)
    options = dict(num_steps_per_iter=2, bootstrap_iters=1, refit_iters=4, num_samples=16,
                   train_kwargs={"num_epochs": 2, "batch_size": 4})
    sup = module.FootPredictionSupervisor(env, **options)
    assert sup.use_bootstrap_footholds()
    # Mimic the dimension probe before env.observation_manager is assigned.
    sup.pre_step(env)
    assert sup.step_count == 1
    manager = NS(_obs_buffer=None, _group_obs_term_names=["policy", "critic", *WIDTHS])
    env.observation_manager = manager

    def group(name, update_history=False):
        if name in ("policy", "critic"):
            sup.pre_step(env)
            return torch.zeros(4, 1)
        value = torch.zeros(4, WIDTHS[name])
        if name == "system_state":
            value[:, 0] = env.common_step_counter
        elif name == "system_contact":
            value[:] = 1.
        elif name == "system_pose":
            value[:, [3, 10, 17]] = 1.
            value[:, 8], value[:, 15] = .1, -.1
        return value

    manager.compute_group = group
    with torch.inference_mode():
        for frame in range(6):
            env.common_step_counter = frame
            env._sim_step_counter = frame * decimation
            ObservationManager.compute(manager, update_history=True)
            ObservationManager.compute(manager)
            assert sup.step_count == frame + 1
            if frame == 4:
                stamps = [int(x[0, 0]) for x in sup.buffers["system_state"]]
                assert stamps == [1, 2, 3], stamps
                assert sup.use_bootstrap_footholds()
                print("Control frames 2,3,4 recorded previous cached frames:", stamps)
    assert sup.buffers is None and sup.model_ready and not sup.use_bootstrap_footholds()
    path = Path(sup.model_path)
    assert path.is_file() and path.name == "foot_model_3.pt"
    with torch.no_grad():
        output = torch.jit.load(str(path))(torch.zeros(4, 74))
        assert output.shape == (4, 4) and torch.isfinite(output).all()
    env.cfg = NS(log_dir=str(Path(directory) / "new"), load_run_dir=directory)
    warm = module.FootPredictionSupervisor(env, **options)
    assert warm.warm_started and not warm.use_bootstrap_footholds() and warm.step_count == 0
    frozen = module.FootPredictionSupervisor(env, train=False)
    frozen.pre_step(env)
    assert frozen.step_count == 0 and not frozen.use_bootstrap_footholds()
    print("Probe, duplicate calls, real CPU refit, TorchScript, warm start and train=False OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--supervisor", type=Path, default=FPM / "supervisor.py")
    args = parser.parse_args()
    if not args.supervisor.is_file():
        parser.error(f"Missing file: {args.supervisor}. Use --supervisor for the upstream source.")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    module = load_source(args.supervisor)
    cfg = load_cfg_from_registry(WYS_TASK, "env_cfg_entry_point")
    agent = load_cfg_from_registry(WYS_TASK, "rsl_rl_cfg_entry_point")
    print("X2 envs, dt, decimation, rollout:", cfg.scene.num_envs, cfg.sim.dt, cfg.decimation, agent.num_steps_per_env)
    with TemporaryDirectory() as directory:
        schedule(module, directory, agent.num_steps_per_env)
        lifecycle(module, directory, cfg.decimation)
