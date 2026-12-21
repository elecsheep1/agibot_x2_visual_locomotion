"""Audit only the real PPO rollout, excluding setup and controlled resets."""
import math
from unittest.mock import patch

import torch
from check_wys_bootstrap import OnPolicyRunner, check, run
from check_wys_full_map import probe, verify_logs
from check_wys_registered_rewards import WEIGHTS, WYSRewardsCfg, WYSTerminationsCfg


def verify(cfg, agent, args):
    assert isinstance(cfg.rewards, WYSRewardsCfg) and isinstance(cfg.terminations, WYSTerminationsCfg)
    original = OnPolicyRunner.learn
    keys = ["time_out", "bad_orientation", "nan_state"]

    def audit(runner, *args, **kwargs):
        env = runner.env.unwrapped
        rm, tm = env.reward_manager, env.termination_manager
        assert list(rm.active_terms) == list(WEIGHTS)
        assert set(tm.active_terms) == set(keys)
        weights = torch.tensor(list(WEIGHTS.values()), device=env.device)
        for name, weight in WEIGHTS.items():
            assert rm.get_term_cfg(name).weight == weight
        compute = rm.compute
        values, flags = [], []

        def observed(dt):
            total = compute(dt)
            step = rm._step_reward.clone()
            done = torch.stack([tm.get_term(k) for k in keys], dim=1)
            assert torch.isfinite(step).all() and (step * weights >= 0).all()
            torch.testing.assert_close(total, step.sum(1)*dt, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(step[:, -1], -20.*done[:, 1:].any(1).float())
            values.append(step*dt)
            flags.append(done)
            return total

        with patch.object(rm, "compute", observed):
            result = original(runner, *args, **kwargs)
        samples, endings = torch.cat(values), torch.cat(flags)
        assert samples.shape == (480, 14) and not endings[:, 2].any()
        print("Per control step: mean, minimum, maximum, nonzero count")
        for name, col in zip(WEIGHTS, samples.T):
            print(f"STAT {name:25s} {col.mean():.8f} {col.min():.8f} {col.max():.8f} {col.count_nonzero().item()}")
        print("PPO rollout OK", samples.shape, samples.sum(1).mean().item(), dict(zip(keys, endings.sum(0).tolist())))
        return result

    def logs(env, path):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        events = EventAccumulator(path).Reload()
        for prefix, names in (("Episode_Reward", WEIGHTS), ("Episode_Termination", keys)):
            for name in names:
                points = events.Scalars(f"{prefix}/{name}")
                assert points and all(math.isfinite(p.value) for p in points)
        print("TensorBoard 14 reward and 3 termination tags OK")
        verify_logs(env, path)

    with patch.object(OnPolicyRunner, "learn", audit):
        check(cfg, agent, args, verify_logs=logs, full_map_check=probe)


if __name__ == "__main__":
    run(verify, training=True)
