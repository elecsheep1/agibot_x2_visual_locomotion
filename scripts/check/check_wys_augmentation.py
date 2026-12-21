"""Check the WYS symmetry callback with real RSL-RL TensorDict observations."""
import csv

import gymnasium as gym
import torch
from tensordict import TensorDict
from isaaclab_tasks.utils import launch_simulation

from check_wys_groups import ROOT, WYS_TASK, build_reference, run


def verify(env, augment):
    expected = build_reference(env.unwrapped)
    with (ROOT / "logs/x2_symmetry/axes.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    perm = [int(r["mirror_index"]) for r in rows]
    obs, _ = env.reset()
    assert isinstance(obs, TensorDict)
    assert {"policy", "critic", "system_state"} <= set(obs.keys())
    for step in range(4):
        a = .05 * torch.sin(torch.arange(124, device=env.device).reshape(4, 31) + step)
        obs, _, _, _ = env.step(a)
        # PPO action for the current observation differs from its last_action term.
        actions = a.roll(1, dims=-1)
        obs = obs[:3].clone() if step % 2 else obs.clone()
        n = obs.batch_size[0]
        actions = actions[:n]
        obs["sample_id"] = torch.arange(n, device=env.device).unsqueeze(1)
        saved, before = obs.clone(), actions.clone()
        for with_obs, with_actions in ((True, True), (True, False), (False, True)):
            out, act = augment(env=env, obs=obs if with_obs else None,
                               actions=actions if with_actions else None)
            if with_obs:
                assert isinstance(out, TensorDict) and out.batch_size == torch.Size([2*n])
                assert out.device == saved.device and set(out.keys()) == set(saved.keys())
                for key, x in saved.items():
                    target = expected(x, key) if key in ("policy", "critic") else x
                    torch.testing.assert_close(out[key][:n], x, atol=0, rtol=0)
                    torch.testing.assert_close(out[key][n:], target, atol=0, rtol=0)
            else:
                assert out is None
            if with_actions:
                assert act.shape == (2*n, 31)
                target = before[:, perm] * before.new_tensor([int(r["sign"]) for r in rows])
                torch.testing.assert_close(act[:n], before, atol=0, rtol=0)
                torch.testing.assert_close(act[n:], target, atol=0, rtol=0)
            else:
                assert act is None
            torch.testing.assert_close(actions, before, atol=0, rtol=0)
            assert set(obs.keys()) == set(saved.keys())
            for key in saved.keys():
                torch.testing.assert_close(obs[key], saved[key], atol=0, rtol=0)
    print("WYS TensorDict OK: B=4/3, all three PPO calls, original-first order, FPM and input preservation")


def check(cfg, agent, args):
    """Exercise the actual WYS callback without training or registering symmetry."""
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_symmetry import wys_symmetry_augmentation

    assert args.task == WYS_TASK
    cfg.scene.num_envs = 4
    terrain = cfg.scene.terrain.terrain_generator
    terrain.num_rows, terrain.num_cols = 2, 4
    with launch_simulation(cfg, args), torch.inference_mode():
        raw = gym.make(args.task, cfg=cfg)
        try:
            verify(RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions), wys_symmetry_augmentation)
        finally:
            raw.close()


if __name__ == "__main__":
    run(check, training=True)
