from isaaclab.utils.configclass import configclass
from isaaclab_rl.rsl_rl import RslRlSymmetryCfg

from ....mdp.wys.wys_symmetry import wys_symmetry_augmentation
from .rsl_rl_ppo_cfg import X2RoughRunnerCfg


@configclass
class X2WatchYourStepRunnerCfg(X2RoughRunnerCfg):

    # -- Experiment
    experiment_name = "x2_watch_your_step"

    # -- Training
    num_steps_per_env = 24
    max_iterations = 40000
    save_interval = 5000

    def __post_init__(self):
        super().__post_init__()

        # -- PPO
        self.algorithm.entropy_coef = 0.005

        # -- WYS symmetry augmentation
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=False,
            data_augmentation_func=wys_symmetry_augmentation,
        )


@configclass
class X2WatchYourStepV4RunnerCfg(X2WatchYourStepRunnerCfg):
    experiment_name = "x2_wys_v4"
    save_interval = 500


@configclass
class X2WatchYourStepV5RunnerCfg(X2WatchYourStepRunnerCfg):
    experiment_name = "x2_wys_v5"
    save_interval = 500
