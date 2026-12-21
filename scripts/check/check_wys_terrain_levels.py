"""Check WYS initial terrain levels and deterministic curriculum cases."""
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import torch
from isaaclab_tasks.utils import launch_simulation, load_cfg_from_registry

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/rsl_rl"))
from runtime import run
from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import WYS_TASK


def check(cfg, agent, args):
    """Test the registered curriculum with six terrain rows and real terrain origins."""
    assert args.task == WYS_TASK
    terrain_cfg = cfg.scene.terrain
    assert terrain_cfg.max_init_terrain_level == 2, terrain_cfg.max_init_terrain_level
    assert terrain_cfg.terrain_generator.curriculum
    assert load_cfg_from_registry("X2-Velocity-Rough-v0", "env_cfg_entry_point").scene.terrain.max_init_terrain_level == 5
    cfg.scene.num_envs = 16
    terrain_cfg.terrain_generator.num_rows = 6
    terrain_cfg.terrain_generator.num_cols = 4
    with launch_simulation(cfg, args), torch.inference_mode():
        from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.curriculum import terrain_levels_vel_after_step
        raw = gym.make(args.task, cfg=cfg)
        try:
            env = raw.unwrapped
            terrain = env.scene.terrain
            levels = terrain.terrain_levels
            assert int(levels.min()) >= 0 and int(levels.max()) <= 2
            print("Initial levels:", levels.tolist())
            assert "terrain_levels" in env.curriculum_manager.active_terms
            assert cfg.curriculum.terrain_levels.func is terrain_levels_vel_after_step
            distances = torch.linalg.vector_norm(env.scene["robot"].data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2], dim=1)
            print("Before first reset: distance range", distances.min().item(), distances.max().item(), "promotion threshold", terrain.cfg.terrain_generator.size[0] / 2)
            initial = levels.clone()
            initial_origins = terrain.env_origins.clone()
            for _ in range(2):
                env.reset()
                assert torch.equal(levels, initial)
                torch.testing.assert_close(terrain.env_origins, initial_origins)
                torch.testing.assert_close(env.curriculum_manager._curriculum_state["terrain_levels"], initial.float().mean())
            print("Initial and repeated zero-step resets OK")
            for phase in ("reset", "partial timeout"):
                if phase == "partial timeout":
                    env.episode_length_buf[1::2] = env.max_episode_length - 1
                    _, _, terminated, timeout, _ = env.step(torch.zeros(16, 31, device=env.device))
                    assert timeout[1::2].all() and not timeout[::2].any() and not terminated.any()
                shared = env.curriculum_manager._curriculum_state["terrain_levels"]
                torch.testing.assert_close(shared, levels.float().mean())
                print(f"Shared level after {phase}: {shared.item()}, levels={levels.tolist()}")
            # Keep real terrain update logic. Supply controlled displacements and commands.
            ids = torch.arange(5, device=env.device)
            levels[ids] = levels.new_tensor([2, 1, 1, 0, 1])
            untouched = levels[5:].clone()
            origins = terrain.env_origins.clone()
            pos = origins.clone()
            half = terrain.cfg.terrain_generator.size[0] / 2
            pos[0, 0] += half + .5
            command = pos.new_zeros((env.num_envs, 3))
            command[[0, 1, 3], 0] = 1.
            command[4, 2] = .8
            class Scene(dict):
                pass
            scene = Scene(robot=SimpleNamespace(data=SimpleNamespace(root_pos_w=SimpleNamespace(torch=pos))))
            scene.terrain, scene.env_origins = terrain, origins
            test_env = SimpleNamespace(scene=scene, max_episode_length_s=env.max_episode_length_s,
                                       command_manager=SimpleNamespace(get_command=lambda _: command))
            test_env.episode_length_buf = torch.ones_like(env.episode_length_buf)
            test_env.episode_length_buf[0] = 0
            test_env.num_envs, test_env.device = env.num_envs, env.device
            mean = terrain_levels_vel_after_step(test_env, ids)
            assert levels[:5].tolist() == [2, 0, 1, 0, 1]
            torch.testing.assert_close(mean, levels.float().mean())
            test_env.episode_length_buf[0] = 1
            mean = terrain_levels_vel_after_step(test_env, ids[:1])
            print("Mixed zero-step and active IDs OK")
            assert levels[:5].tolist() == [3, 0, 1, 0, 1], levels
            assert torch.equal(levels[5:], untouched)
            torch.testing.assert_close(mean, levels.float().mean())
            torch.testing.assert_close(terrain.env_origins[ids], terrain.terrain_origins[levels[ids], terrain.terrain_types[ids]])
            print("Terrain OK: promotion above initial cap, demotion, standing, lower bound, turning, untouched IDs")
        finally:
            raw.close()


if __name__ == "__main__":
    run(check, training=True)
