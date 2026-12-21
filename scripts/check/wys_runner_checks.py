"""Assertions shared by registry and Hydra integration checks."""


def check_wys_runner(agent):
    assert agent.experiment_name == "x2_watch_your_step"
    assert (agent.num_steps_per_env, agent.max_iterations, agent.save_interval) == (24, 40000, 5000)
    assert agent.obs_groups == {"actor": ["policy"], "critic": ["critic"]}
    for model in (agent.actor, agent.critic):
        assert list(model.hidden_dims) == [512, 256, 128]
        assert model.activation == "elu" and not model.obs_normalization
    assert agent.actor.distribution_cfg.init_std == 1.
    expected = dict(entropy_coef=.005, learning_rate=.001, schedule="adaptive", gamma=.99,
                    lam=.95, desired_kl=.01, max_grad_norm=1., num_learning_epochs=5,
                    num_mini_batches=4, clip_param=.2, value_loss_coef=1.,
                    use_clipped_value_loss=True, normalize_advantage_per_mini_batch=False)
    for key, value in expected.items():
        actual = getattr(agent.algorithm, key)
        assert actual == value, (key, actual, value)
    print("WYS runner OK: 24 steps, 40000 iterations, save 5000, entropy 0.005, MLPs and PPO defaults")
