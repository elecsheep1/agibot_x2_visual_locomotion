"""Train the X2 visual locomotion task with single-stage PPO."""
from datetime import datetime

import gymnasium as gym
from rsl_rl.runners import OnPolicyRunner
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import launch_simulation
from runtime import ROOT, WYS_PLAY_FOR, run


def train(env_cfg, agent_cfg, args):
    """Start a training run or continue from --checkpoint."""
    if args.max_iterations is not None:
        agent_cfg.max_iterations = args.max_iterations
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    log_dir = ROOT / "logs/rsl_rl" / agent_cfg.experiment_name / run_id
    env_cfg.log_dir = str(log_dir)
    with launch_simulation(env_cfg, args):
        env = gym.make(args.task, cfg=env_cfg)
        try:
            runner_cls = OnPolicyRunner
            if args.task in WYS_PLAY_FOR:
                from wys_runner import WYSOnPolicyRunner, attach_wys_supervisor

                attach_wys_supervisor(env, agent_cfg.num_steps_per_env)
                runner_cls = WYSOnPolicyRunner
            env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            runner = runner_cls(env, agent_cfg.to_dict(), log_dir=str(log_dir), device=agent_cfg.device)
            if args.checkpoint:
                runner.load(str(args.checkpoint.resolve()), map_location=agent_cfg.device)
            dump_yaml(str(log_dir / "params/env.yaml"), env_cfg)
            dump_yaml(str(log_dir / "params/agent.yaml"), agent_cfg)
            runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
        finally:
            env.close()


if __name__ == "__main__":
    run(train, training=True)
