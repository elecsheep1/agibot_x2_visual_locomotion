"""CPU-only checkpoint round trip with the X2 runner and a synthetic vector environment."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import Mock

import torch
from tensordict import TensorDict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/rsl_rl"))
from runtime import handle_deprecated_rsl_rl_cfg, version
from isaaclab_tasks.utils import load_cfg_from_registry
from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import WYS_TASK
from x2_visual_locomotion.tasks.manager_based.locomotion.wys_foot_pred.supervisor import FootPredictionSupervisor
from wys_runner import WYSOnPolicyRunner, prepare_wys_resume


def check(tmp):
    cfg = load_cfg_from_registry(WYS_TASK, "env_cfg_entry_point")
    agent = load_cfg_from_registry(WYS_TASK, "rsl_rl_cfg_entry_point")
    assert cfg.wys_resume_steps == 0 and cfg.wys_ppo_checkpoint is None
    agent = handle_deprecated_rsl_rl_cfg(agent, version("rsl-rl-lib"))
    agent.device = "cpu"
    cfg.log_dir = str(tmp)
    env = NS(cfg=cfg, num_envs=64, num_actions=31, device="cpu", _sim_step_counter=0)
    env.unwrapped = env
    obs = TensorDict({"policy": torch.zeros(64, 207), "critic": torch.zeros(64, 900)}, batch_size=[64])
    env.get_observations = lambda: obs
    runner = WYSOnPolicyRunner(env, agent.to_dict(), log_dir=None, device="cpu")
    runner.logger.save_model = Mock()
    prepare_wys_resume(cfg, agent, None, training=True)
    sup = env._wys_supervisor = FootPredictionSupervisor(env)
    assert sup.step_count == 0 and sup.use_bootstrap_footholds()
    path = tmp / "model_5000.pt"
    exact = tmp / "foot_model_4005.pt"
    for i in (4005, 4505, 5005):
        (tmp / f"foot_model_{i}.pt").touch()
    torch.jit.save(torch.jit.script(torch.nn.Linear(74, 4)), str(exact))
    sup.model_path, sup.model_ready = str(exact), True
    sup.step_count = 5001 * 24
    runner.current_learning_iteration = 5000
    runner.save(str(path), {"other": 42})
    prepare_wys_resume(cfg, agent, path, training=True)
    resumed = env._wys_supervisor = FootPredictionSupervisor(env)
    assert resumed.model_path == str(exact) and resumed.warm_started
    assert torch.jit.load(resumed.model_path)(torch.zeros(1, 74)).shape == (1, 4)
    assert resumed.step_count == 120024 and not resumed.use_bootstrap_footholds()
    old = next(runner.alg.actor.parameters()).detach().clone()
    with torch.no_grad():
        next(runner.alg.actor.parameters()).zero_()
    runner.alg.learning_rate = 0.123
    info = runner.load(str(path), map_location="cpu")
    assert runner.alg.learning_rate == runner.alg.optimizer.param_groups[0]["lr"] != 0.123
    assert info["other"] == 42 and runner.current_learning_iteration == 5001
    torch.testing.assert_close(next(runner.alg.actor.parameters()), old)
    print("Runner save/load: 5000 -> 5001, exact FPM beats filename, actor and infos OK")
    resumed.pre_step(env)
    assert resumed.step_count == 120024
    env._sim_step_counter = 4
    resumed.pre_step(env)
    resumed.pre_step(env)
    assert resumed.step_count == 120025 and resumed.buffers is None
    stamps, fits = [], []
    resumed._record = lambda e: stamps.append(resumed.step_count)
    resumed._refit = lambda: fits.append(resumed.step_count)
    for count in range(120026, 139814):
        env._sim_step_counter += 4
        resumed.pre_step(env)
    assert stamps == list(range(132000, 139813)) and fits == [139813]
    print("Interrupted window skipped, next 7813 frames and fit at count 139813 OK")
    prepare_wys_resume(cfg, agent, path, training=False)
    env.num_envs = 1
    frozen = FootPredictionSupervisor(env)
    frozen.pre_step(env)
    assert not frozen.train and frozen.step_count == 120024 and frozen.warm_started
    env.num_envs = 64
    exact.unlink()
    try:
        prepare_wys_resume(cfg, agent, path, training=True)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Missing explicitly linked FPM silently ignored")
    legacy = tmp / "model_11.pt"
    torch.save({"iter": 11, "infos": None}, legacy)
    prepare_wys_resume(cfg, agent, legacy, training=True)
    resumed = FootPredictionSupervisor(env)
    assert resumed.step_count == 288 and resumed.use_bootstrap_footholds()
    torch.save({"iter": 5000, "infos": None}, path)
    prepare_wys_resume(cfg, agent, path, training=True)
    assert cfg.wys_resume_model == str(tmp / "foot_model_4505.pt")
    torch.save({"iter": 5000, "infos": {"wys": {"step_count": 120025, "rollout": 24, "model": None}}}, path)
    prepare_wys_resume(cfg, agent, path, training=True)
    assert FootPredictionSupervisor(env).use_bootstrap_footholds()
    agent.num_steps_per_env = 12
    try:
        prepare_wys_resume(cfg, agent, path, training=True)
    except ValueError:
        pass
    else:
        raise AssertionError("Inconsistent rollout length accepted")
    print("Legacy fallback, explicit Bootstrap, missing FPM, play and rollout mismatch OK")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(42)
    with TemporaryDirectory() as directory:
        check(Path(directory))
