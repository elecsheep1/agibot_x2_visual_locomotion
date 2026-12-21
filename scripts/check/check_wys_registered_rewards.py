"""Check the registered WYS task without overriding rewards or terminations."""
from check_wys_rewards import WYS_TASK, WYSRewardsCfg, load_cfg_from_registry, run
from check_wys_terminations import WYSTerminationsCfg, verify_environment
from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import TASKS
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.rewards import X2RewardsCfg
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.terminations import X2TerminationsCfg

WEIGHTS = {
    "track_lin_vel_xy_exp": 1., "track_ang_vel_z_exp": 1., "stand_still": 2.5,
    "lin_vel_z_l2": -.5, "ang_vel_xy_l2": -.05, "dof_torques_l2": -1e-5,
    "dof_acc_l2": -2.5e-8, "action_rate_l2": -.01, "undesired_contacts": -1.,
    "joint_deviation_legs": -1., "joint_deviation_waist": -1.,
    "joint_deviation_arms": -.1, "upright_posture": .25, "termination_penalty": -20.,
}


def check(cfg, agent, args):
    assert args.task == WYS_TASK
    assert isinstance(cfg.rewards, WYSRewardsCfg), type(cfg.rewards)
    assert isinstance(cfg.terminations, WYSTerminationsCfg), type(cfg.terminations)
    assert not hasattr(cfg.rewards, "termination")
    assert not hasattr(cfg.terminations, "base_contact")
    for name, weight in WEIGHTS.items():
        assert getattr(cfg.rewards, name).weight == weight, name
    for task in TASKS:
        if task != WYS_TASK:
            other = load_cfg_from_registry(task, "env_cfg_entry_point")
            assert isinstance(other.rewards, X2RewardsCfg), task
            assert isinstance(other.terminations, X2TerminationsCfg), task
            assert other.rewards.termination.weight == -200. and other.terminations.base_contact, task
    print("Registered WYS weights and non-WYS task isolation OK")
    verify_environment(cfg, args)


if __name__ == "__main__":
    run(check, training=True)
