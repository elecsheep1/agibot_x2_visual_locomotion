"""Dry run the proposed 500-iteration fixed-foothold phase, without training."""
from copy import copy

import gymnasium as gym
import torch
from check_wys_bootstrap import check_obs, check_wys_runner, launch_simulation, run
from check_wys_registered_rewards import WEIGHTS
from runtime import WYS_PLAY_FOR
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_observations import wys_bootstrap_footholds


def check(cfg, agent, args):
    """Check fresh Bootstrap settings, instantiate the requested batch and inspect actual observations."""
    assert args.task in WYS_PLAY_FOR and args.checkpoint is None and not agent.resume
    assert args.max_iterations == 500 and agent.save_interval == 100
    assert agent.experiment_name == "x2_wys_bootstrap" and agent.logger == "tensorboard"
    assert args.num_envs == cfg.scene.num_envs and args.seed == agent.seed == cfg.seed
    assert agent.max_iterations == 40000 and agent.check_for_nan
    # The shared checker expects the original experiment name and save interval.
    defaults = copy(agent)
    defaults.experiment_name, defaults.save_interval = "x2_watch_your_step", 5000
    check_wys_runner(defaults)
    sym = agent.algorithm.symmetry_cfg
    assert sym.use_data_augmentation and not sym.use_mirror_loss
    terrain = cfg.scene.terrain.terrain_generator
    assert (terrain.num_rows, terrain.num_cols) == (10, 20)
    with launch_simulation(cfg, args), torch.inference_mode():
        raw = gym.make(args.task, cfg=cfg)
        try:
            base = raw.unwrapped
            obs, _ = raw.reset()
            assert base.action_manager.total_action_dim == 31
            assert {n: base.reward_manager.get_term_cfg(n).weight for n in base.reward_manager.active_terms} == WEIGHTS
            assert set(base.termination_manager.active_terms) == {"time_out", "bad_orientation", "nan_state"}
            modes = base.event_manager.active_terms
            assert {m: len(v) for m, v in modes.items() if v} == {"startup": 6, "reset": 5, "interval": 2}
            assert set(modes["interval"]) == {"push_robot", "gravity_assist"}
            assert "wys_prediction_cache" in modes["reset"]
            fixed = torch.tensor([[0., .1, 0., -.1]], device=base.device).expand(base.num_envs, 4)
            for step in range(2):
                if step:
                    obs, *_ = raw.step(torch.zeros(base.num_envs, 31, device=base.device))
                check_obs(obs, base)
                torch.testing.assert_close(wys_bootstrap_footholds(base), fixed)
                torch.testing.assert_close(obs["critic"][:, -102:][:, [0, 1, 51, 52]], fixed)
            print("Bootstrap preflight OK", base.device, "envs", base.num_envs, "seed", cfg.seed,
                  "iterations", args.max_iterations, "save", agent.save_interval,
                  "transitions", base.num_envs * agent.num_steps_per_env * args.max_iterations)
        finally:
            raw.close()


if __name__ == "__main__":
    run(check, training=True)
