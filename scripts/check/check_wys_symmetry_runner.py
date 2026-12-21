"""Check WYS-only symmetry registration and observe the actual PPO callback."""
from check_wys_bootstrap import WYS_TASK, check, run
from isaaclab_tasks.utils import load_cfg_from_registry
from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import TASKS
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_symmetry import wys_symmetry_augmentation


def verify(cfg, agent, args):
    """Run one augmented CPU PPO iteration with the registered configuration."""
    assert args.task == WYS_TASK
    sym = agent.algorithm.symmetry_cfg
    assert sym is not None, "WYS Runner has no algorithm.symmetry_cfg"
    assert sym.use_data_augmentation and not sym.use_mirror_loss
    assert sym.data_augmentation_func is wys_symmetry_augmentation
    for task in TASKS:
        if task != WYS_TASK:
            other = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
            assert other.algorithm.symmetry_cfg is None, task
    print("WYS symmetry configuration and task isolation OK")
    check(cfg, agent, args)


if __name__ == "__main__":
    run(verify, training=True)
