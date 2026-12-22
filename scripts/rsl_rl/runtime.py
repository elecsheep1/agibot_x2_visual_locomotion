"""Shared Isaac Lab CLI, task registration and Hydra overrides."""
import argparse
from importlib.metadata import version
from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
import sys
from pathlib import Path

from isaaclab_tasks.utils import add_launcher_args, setup_preset_cli
from isaaclab_tasks.utils.hydra import hydra_task_config

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/x2_visual_locomotion"))
from x2_visual_locomotion import CREF_TASK, TASK
from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import WYS_PLAY_FOR, WYS_PLAY_TASK, WYS_TASK


def run(main, *, training):
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--num_envs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--checkpoint", type=Path, required=not training)
    if training:
        parser.add_argument("--max_iterations", type=int)
    else:
        parser.add_argument("--steps", type=int, default=1000)
    add_launcher_args(parser)
    args, overrides = setup_preset_cli(parser)
    if args.task == CREF_TASK:
        parser.error("CReF is configuration-only until the actor and PPO integration are implemented.")
    if training and args.task in WYS_PLAY_FOR.values():
        parser.error("Select the matching WYS training task instead of a Play task.")
    if not training:
        args.task = WYS_PLAY_FOR.get(args.task, args.task)
    sys.argv = [sys.argv[0], *overrides]

    @hydra_task_config(args.task, "rsl_rl_cfg_entry_point")
    def configured(env_cfg, agent_cfg):
        if args.num_envs is not None:
            env_cfg.scene.num_envs = args.num_envs
        if args.seed is not None:
            agent_cfg.seed = args.seed
        env_cfg.seed = agent_cfg.seed
        if args.device:
            env_cfg.sim.device = args.device
        agent_cfg.device = env_cfg.sim.device
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, version("rsl-rl-lib"))
        # Restore the supervisor settings before creating the vector wrapper.
        if args.task in WYS_PLAY_FOR or args.task in WYS_PLAY_FOR.values():
            from wys_runner import prepare_wys_resume

            prepare_wys_resume(env_cfg, agent_cfg, args.checkpoint, training=training)
        main(env_cfg, agent_cfg, args)

    configured()
