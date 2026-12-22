"""CPU integration check for the registered WYS observations and one real PPO update."""
import sys
from wys_runner_checks import check_wys_runner
from pathlib import Path
from tempfile import TemporaryDirectory

import gymnasium as gym
import torch
from isaaclab_tasks.utils import launch_simulation
from rsl_rl.runners import OnPolicyRunner

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rsl_rl"))
from runtime import run
from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import WYS_TASK


from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_events import get_wys_drift
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_observations import wys_foothold_scan
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.observations import proprioceptive_state


def check_obs(obs, base):
    for key, width in (("policy", 207), ("critic", 900), ("system_state", 74)):
        assert obs[key].shape == (base.num_envs, width), (key, obs[key].shape)
        assert torch.isfinite(obs[key]).all(), key
    torch.testing.assert_close(obs["system_state"], proprioceptive_state(base))
    for group, include_z in (("policy", True), ("critic", False)):
        term = base.action_manager.get_term("joint_pos")
        feedback = term.policy_action if include_z and hasattr(term, "policy_action") else base.action_manager.action
        torch.testing.assert_close(obs[group][:, 74:105], feedback.clamp(-10, 10))
        scan = obs[group][:, -102:]
        ref = wys_foothold_scan(base, include_z=include_z, alignment="full").clamp(-1, 1)
        assert scan.abs().max() <= 1
        torch.testing.assert_close(scan, ref, atol=0.100001 if include_z else 1e-6, rtol=0)


def check(env_cfg, agent_cfg, args, *, verify_logs=None, full_map_check=None):
    """Verify the WYS bootstrap training path on CPU environments."""
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    assert args.task == WYS_TASK and agent_cfg.device == "cpu"
    check_wys_runner(agent_cfg)
    env_cfg.scene.num_envs = 20 if full_map_check else 4
    generator = env_cfg.scene.terrain.terrain_generator
    if full_map_check is None:
        generator.num_rows, generator.num_cols = (6 if verify_logs else 2), 4
    with TemporaryDirectory(prefix="wys_bootstrap_") as tmp, launch_simulation(env_cfg, args):
        if full_map_check:
            from unittest.mock import patch
            from x2_visual_locomotion.tasks.manager_based.locomotion.terrain.generator import SeededTerrainGenerator
            built = []
            init = SeededTerrainGenerator.__init__
            def tracked_init(self, *args, **kwargs):
                init(self, *args, **kwargs)
                built.append(self.terrain_origins.shape)
            with patch.object(SeededTerrainGenerator, "__init__", tracked_init):
                raw = gym.make(args.task, cfg=env_cfg)
            print("Actual SeededTerrainGenerator builds", built, flush=True)
            assert built == [(10, 20, 3)]
        else:
            raw = gym.make(args.task, cfg=env_cfg)
        try:
            base = raw.unwrapped
            if full_map_check:
                with torch.no_grad():
                    full_map_check(base)
            env = RslRlVecEnvWrapper(raw, clip_actions=agent_cfg.clip_actions)
            check_obs(env.get_observations(), base)
            initial = get_wys_drift(base).clone()
            obs, _ = env.reset()
            check_obs(obs, base)
            assert (initial != get_wys_drift(base)).any(1).all()
            before = get_wys_drift(base).clone()
            base.episode_length_buf[1::2] = base.max_episode_length - 1
            obs, _, dones, _ = env.step(torch.zeros(base.num_envs, env.num_actions))
            check_obs(obs, base)
            mask = dones.reshape(-1).bool()
            assert mask.any() and not mask.all(), mask
            assert torch.equal((before != get_wys_drift(base)).any(1), mask)
            env.reset()
            print("WYS bootstrap observations, full/partial reset OK")

            runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=tmp, device="cpu")
            models = (runner.alg.actor, runner.alg.critic)
            weights = [next(m for m in model.modules() if isinstance(m, torch.nn.Linear)).weight
                       for model in models]
            assert [w.shape[1] for w in weights] == [207, 900]
            assert runner.alg.entropy_coef == .005
            for model, output in zip(models, (31, 1)):
                widths = [m.out_features for m in model.modules() if isinstance(m, torch.nn.Linear)]
                assert widths == [512, 256, 128, output], widths
            old = [w.detach().clone() for w in weights]
            sym = runner.alg.symmetry
            calls = []
            if agent_cfg.algorithm.symmetry_cfg is not None:
                from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_symmetry import (
                    wys_symmetry_augmentation,
                )
                assert sym and sym["use_data_augmentation"] and not sym["use_mirror_loss"]
                callback = sym["data_augmentation_func"]
                assert callback is wys_symmetry_augmentation

                def observe(env, obs, actions=None):
                    out, act = callback(env=env, obs=obs, actions=actions)
                    if obs is not None and actions is not None:
                        n = obs.batch_size[0]
                        assert out.batch_size == torch.Size([2*n]) and act.shape == (2*n, 31)
                        torch.testing.assert_close(act[:n], actions)
                        for key in obs.keys():
                            torch.testing.assert_close(out[key][:n], obs[key])
                        calls.append((n, 2*n))
                    return out, act

                sym["data_augmentation_func"] = observe
            try:
                runner.learn(num_learning_iterations=1, init_at_random_ep_len=False)
            finally:
                if agent_cfg.algorithm.symmetry_cfg is not None:
                    sym["data_augmentation_func"] = callback
            if agent_cfg.algorithm.symmetry_cfg is not None:
                n = base.num_envs * 6
                assert calls == [(n, 2*n)] * 20, calls
                print(f"WYS PPO augmentation OK: {len(calls)} mini-batches, {n} -> {2*n}")
            for name, model, a, b in zip(("actor", "critic"), models, old, weights):
                assert all(torch.isfinite(param).all() for param in model.parameters())
                print(f"{name} first layer max absolute update: {(b.detach()-a).abs().max().item():.8g}")
                assert torch.isfinite(b).all() and not torch.equal(a, b)
            print("WYS PPO update OK: actor 207, critic 900, both weights changed", flush=True)
            if verify_logs is not None:
                runner.logger.writer.flush()
                verify_logs(base, tmp)
        finally:
            raw.close()


if __name__ == "__main__":
    run(check, training=True)
