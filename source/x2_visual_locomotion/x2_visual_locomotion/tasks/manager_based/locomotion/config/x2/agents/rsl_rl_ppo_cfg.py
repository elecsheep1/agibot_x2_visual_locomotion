"""Single-stage asymmetric PPO. Only the critic sees privileged observations."""
from isaaclab.utils.configclass import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class X2RunnerCfg(RslRlOnPolicyRunnerCfg):
    experiment_name = "x2_ultra_visual_rough"
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 50
    obs_groups = {"actor": ["policy", "depth"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class X2RoughRunnerCfg(X2RunnerCfg):
    experiment_name = "x2_velocity_rough"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}


@configclass
class X2FlatRunnerCfg(X2RoughRunnerCfg):
    experiment_name = "x2_velocity_flat"
