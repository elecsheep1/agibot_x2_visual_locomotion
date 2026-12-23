"""6.9.8 CPU/GPU PhysX acceptance: real RSL-RL PPO and two online FPM fits."""
from datetime import datetime
from functools import partial
import json
import math
import time
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from pathlib import Path
import sys
from unittest.mock import patch

import gymnasium as gym
import torch
from isaaclab_tasks.utils import launch_simulation
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rsl_rl"))
from runtime import ROOT, WYS_PLAY_FOR, run
import wys_runner
from x2_visual_locomotion.tasks.manager_based.locomotion.wys_foot_pred import inference, supervisor
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys import wys_observations as obs_fn

N, ROLLOUT, ITERS = 20, 24, 6
FITS = [56, 128]


def check(cfg, agent, args):
    """Run a fresh short WYS training acceptance, never resume a production run."""
    assert args.task in WYS_PLAY_FOR and not args.checkpoint
    assert agent.num_steps_per_env == ROLLOUT
    cfg.scene.num_envs = args.num_envs or N
    agent.save_interval = 1
    out = ROOT / "logs/wys_joint_check" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    cfg.log_dir = str(out)
    print("Acceptance directory", out)
    with launch_simulation(cfg, args):
        raw = gym.make(args.task, cfg=cfg)
        try:
            audit(raw, cfg, agent, out)
        finally:
            raw.close()


def audit(raw, cfg, agent, out):
    base = raw.unwrapped
    N = base.num_envs
    cuda = str(base.device).startswith("cuda")
    backend = type(cfg.sim.physics).__name__
    print("Physics", backend, "device", base.device, "terrain", base.scene.terrain.terrain_origins.shape)
    assert "physx" in backend.lower() and "wys_prediction_cache" in base.event_manager.active_terms["reset"]
    # Only shorten the supervisor schedule. Use the production model, trainer and PPO.
    factory = partial(supervisor.FootPredictionSupervisor, bootstrap_iters=1, refit_iters=3, num_samples=N*32)
    with patch.object(wys_runner, "FootPredictionSupervisor", factory):
        sup = wys_runner.attach_wys_supervisor(raw, ROLLOUT)
    env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
    runner = wys_runner.WYSOnPolicyRunner(env, agent.to_dict(), log_dir=str(out), device=agent.device)
    assert sup.step_count == 0 and not sup.model_ready
    cache = inference.get_wys_foothold_state(base)
    models = [runner.alg.actor, runner.alg.critic]
    weights = [next(m.weight for m in model.modules() if isinstance(m, torch.nn.Linear)) for model in models]
    assert [w.shape[1] for w in weights] == [207, 900]
    previous = [w.detach().clone() for w in weights]
    fixed = obs_fn.wys_bootstrap_footholds(base)
    fits, updates, scans, reads = [], [], [], []
    changes, resets = [0, 0], [0, 0]
    step0 = base._sim_step_counter
    fit_fn, scan_fn, step_fn = supervisor.fit_foot_predictor, obs_fn.wys_height_scan, env.step
    read_fn = inference.get_wys_system_state

    done_history = []

    def fit(states, contacts, poses, **kwargs):
        j = len(fits)
        assert sup.step_count == FITS[j]
        frames = (31, 32)[j]
        for tensor, width in zip((states, contacts, poses), (74, 2, 27)):
            assert tensor.shape == (N, frames, width) and torch.isfinite(tensor).all()
        assert states.std(dim=1).mean() > 0 and contacts.any()
        starts = kwargs["episode_starts"]
        assert starts.shape == (N, frames)
        # The first captured frame is the observation completed one step earlier.
        expected = torch.stack(done_history[-frames-1:-1], dim=1)
        assert torch.equal(starts, expected), (starts.nonzero(), expected.nonzero())
        excluded = int(starts[:, 1:].sum())
        assert excluded > 0
        model, loss = fit_fn(states, contacts, poses, **kwargs)
        assert math.isfinite(loss)
        path = Path(kwargs["save_path"])
        probe = states[:, 0].to(base.device)
        torch.testing.assert_close(torch.jit.load(str(path), map_location=base.device)(probe), model(probe))
        fits.append(dict(step=sup.step_count, model=path.name, samples=N*(frames-1)-excluded, excluded=excluded,
                         val_huber=loss, contact_rate=contacts.mean().item()))
        return model, loss

    def read(env):
        reads.append(sup.step_count)
        return read_fn(env)

    def scan(**kwargs):
        result = scan_fn(**kwargs)
        scans.append((kwargs["predicted_footholds"], result))
        return result

    def step(actions):
        k = sup.step_count + 1
        scans.clear()
        old_model = cache.model
        if k in (35, 105):
            base.episode_length_buf[::3] = base.max_episode_length - 1
        obs, rewards, dones, extras = step_fn(actions)
        term = base.action_manager.get_term("joint_pos")
        if hasattr(term, "policy_velocity"):
            feedback = term.policy_action if term.cfg.average_last_action else base.action_manager.action
            torch.testing.assert_close(obs["policy"][:, 74:105], feedback.clamp(-10, 10))
            assert (obs["policy"][:, 43:74] - term.policy_velocity*.05).abs().max() < .0751
            torch.testing.assert_close(obs["critic"][:, 74:105], base.action_manager.action.clamp(-10, 10))
            torch.testing.assert_close(obs["system_state"][:, 43:74], term._velocity_rel())
            assert torch.equal(~term._has_previous[:, 0], dones.reshape(-1).bool())
        assert torch.equal(obs["system_reset"][:, 0].bool(), dones.reshape(-1).bool())
        done_history.append(dones.reshape(-1).bool().cpu().clone())
        assert base._sim_step_counter == step0 + k * cfg.decimation and sup.step_count == k
        assert torch.isfinite(rewards).all() and torch.isfinite(actions).all()
        for key, width in zip(("policy", "critic", "system_state", "system_contact", "system_pose"),
                              (207, 900, 74, 2, 27)):
            assert obs[key].shape == (N, width) and torch.isfinite(obs[key]).all(), (key, k)
        assert len(scans) == 2 and scans[0][0] is scans[1][0], (k, len(scans))
        xy = scans[0][0]
        for _, s in scans:
            torch.testing.assert_close(s.view(N, 2, 51)[:, :, :2].reshape(N, 4), xy)
        torch.testing.assert_close(obs["critic"][:, -102:], scans[1][1].clamp(-1, 1))
        assert (obs["policy"][:, -102:] - scans[0][1].clamp(-1, 1)).abs().max() <= .10001
        if k < FITS[0]:
            torch.testing.assert_close(xy, fixed)
            assert not reads and cache.model is None
        else:
            j = int(k >= FITS[1])
            assert cache.prediction_step == base._sim_step_counter and cache.predicted_xy is xy
            assert Path(cache.loaded_path).name == fits[j]["model"] and cache.loaded_path == sup.model_path
            assert (cache.model is not old_model) == (k in FITS)
            torch.testing.assert_close(xy, cache.model(obs["system_state"]))
            # Same pose, terrain and drift. Change only the coordinates to bootstrap.
            with patch.object(obs_fn, "predict_wys_footholds", return_value=fixed):
                ref = obs_fn.wys_foothold_scan(base, include_z=False, alignment="full")
            diff = (scans[1][1] - ref).view(N, 2, 51)[:, :, 2:]
            changes[j] += int((diff.abs().amax(dim=(1, 2)) > 1.e-6).sum())
            resets[j] += int(dones.sum())
        return obs, rewards, dones, extras

    update_fn = runner.alg.update

    def update(*args, **kwargs):
        metrics = update_fn(*args, **kwargs)
        assert all(math.isfinite(float(v)) for v in metrics.values())
        delta = []
        for w, prev, model in zip(weights, previous, models):
            assert all(torch.isfinite(p).all() for p in model.parameters())
            delta.append(float((w.detach() - prev).abs().max()))
            prev.copy_(w.detach())
        assert min(delta) > 0
        updates.append(delta)
        print("PPO actor/critic max delta", delta)
        return metrics

    if cuda:
        torch.cuda.synchronize()
    started = time.perf_counter()
    with patch.object(supervisor, "fit_foot_predictor", fit), patch.object(inference, "get_wys_system_state", read), \
         patch.object(obs_fn, "wys_height_scan", scan), patch.object(env, "step", step), \
         patch.object(runner.alg, "update", update):
        runner.learn(num_learning_iterations=ITERS, init_at_random_ep_len=True)
    if cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    runner.logger.writer.flush()
    tb = EventAccumulator(str(out)).Reload()
    if hasattr(cfg.actions.joint_pos, "torque_fraction"):
        tags = [t for t in tb.Tags()["scalars"] if t.startswith(("Limiter/", "Action/", "Torque/"))]
        assert {"Action/ankle_pos_25hz_pp_rad", "Action/joint_vel_25hz_pp", "Action/raw_25hz_pp",
                "Torque/saturation_rate", "Torque/ankle_saturation_rate", "Torque/over_98_rate",
                "Limiter/conflict_rate"} <= set(tags)
        if cfg.actions.joint_pos.track_lateral:
            tags.append("Lateral/samples")
        for tag in tags:
            series = tb.Scalars(tag)
            assert [pt.step for pt in series] == list(range(ITERS)), tag
            assert all(math.isfinite(pt.value) for pt in series)
        print("WYS TensorBoard diagnostics OK", tags)
    for metric in ("train_huber", "val_huber", "excluded_transitions", "samples", "mean_radius_m", "max_abs_xy_m"):
        series = tb.Scalars("FPM/" + metric)
        assert all(math.isfinite(pt.value) for pt in series)
        assert [pt.step for pt in series] == ([2,3,4,5] if metric.endswith("_m") else [2,5])
    for metric in ("train_huber", "val_huber"):
        assert len(tb.Scalars("FPM_epoch/" + metric)) == 50
    assert [pt.value for pt in tb.Scalars("FPM/samples")] == [item["samples"] for item in fits]
    print("Real episode boundaries and production TensorBoard FPM metrics OK")
    assert reads == list(range(56, 145)) and len(updates) == ITERS and min(changes) > 0
    for it in range(ITERS):
        saved = torch.load(out / f"model_{it}.pt", map_location="cpu", weights_only=True)
        meta = saved["infos"]["wys"]
        assert meta["step_count"] == (it+1)*ROLLOUT and meta["rollout"] == ROLLOUT
        assert meta["model"] == (None if it < 2 else fits[int(it == 5)]["model"])
        counts = {int(v["step"]) for v in saved["optimizer_state_dict"]["state"].values()}
        assert counts == {20*(it+1)}, counts
    # Full reset must refresh predictions even without advancing the simulator.
    prior, loaded = cache.predicted_xy, cache.model
    env.reset()
    assert cache.predicted_xy is not prior and cache.model is loaded and sup.step_count == 144
    report = dict(device=str(base.device), audited_transitions_per_sec=N*144/elapsed,
                  torch_peak_MiB=torch.cuda.max_memory_allocated()/2**20 if cuda else None,
                  torch_reserved_MiB=torch.cuda.max_memory_reserved()/2**20 if cuda else None,
                  backend=backend, environments=N, physics_steps=144*cfg.decimation,
                  ppo_delta=updates, optimizer_steps=120, fits=fits, fpm_reads=len(reads),
                  changed_patch_rows=changes, post_fit_resets=resets, checkpoints=ITERS)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print("WYS JOINT PASS", report, flush=True)


if __name__ == "__main__":
    run(check, training=True)
