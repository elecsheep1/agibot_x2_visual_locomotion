"""Load a PPO checkpoint and roll it out in Isaac Lab."""
import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import launch_simulation
from runtime import WYS_PLAY_TASK, WYS_TASK, run


def play(env_cfg, agent_cfg, args):
    """Run inference for --steps control steps."""
    env_cfg.observations.policy.enable_corruption = False
    with launch_simulation(env_cfg, args):
        env = gym.make(args.task, cfg=env_cfg)
        try:
            if args.task in (WYS_TASK, WYS_PLAY_TASK):
                from wys_runner import attach_wys_supervisor

                attach_wys_supervisor(env, agent_cfg.num_steps_per_env)
            env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
            runner.load(str(args.checkpoint.resolve()), map_location=agent_cfg.device)
            policy = runner.get_inference_policy(device=env.device)
            with torch.inference_mode():
                obs = env.get_observations()
                for _ in range(args.steps):
                    obs, _, dones, _ = env.step(policy(obs))
                    policy.reset(dones)
            print(f"Playback completed: {args.steps} steps")
        finally:
            env.close()


if __name__ == "__main__":
    run(play, training=False)
