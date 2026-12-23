"""Resolve Gym configs without creating a simulator, runner or environment."""
import sys
from wys_runner_checks import check_wys_runner
from importlib.metadata import version
from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
from pathlib import Path

from isaaclab_tasks.utils import load_cfg_from_registry

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import CREF_TASK, TASK, TASKS, WYS_PLAY_FOR, WYS_V4_TASK, WYS_V4_PLAY_TASK, WYS_V5_TASK, WYS_V5_PLAY_TASK

for task in TASKS:
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    cfg.validate()
    agent = handle_deprecated_rsl_rl_cfg(agent, version("rsl-rl-lib"))
    # RSL-RL 5 uses separate models. Legacy policy and empirical_normalization are unused.
    agent.actor.validate()
    agent.critic.validate()
    agent.algorithm.validate()
    v4 = task in (WYS_V4_TASK, WYS_V4_PLAY_TASK)
    v5 = task in (WYS_V5_TASK, WYS_V5_PLAY_TASK)
    if v5:
        from isaaclab.envs import mdp
        from x2_visual_locomotion.assets.x2_ultra_v140_cfg import V1_PD
        action = cfg.actions.joint_pos
        assert action.track_frequency and action.track_substep_torque and action.track_lateral
        assert not action.average_joint_velocity and not action.average_last_action
        assert action.torque_fraction == action.target_velocity_fraction == .98
        assert cfg.observations.policy.joint_vel.func is mdp.joint_vel_rel
        assert cfg.observations.policy.actions.func is mdp.last_action
        for group, actuator in cfg.scene.robot.actuators.items():
            assert (actuator.stiffness, actuator.damping) == V1_PD[group]
    if v4:
        from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.observations import policy_last_action, policy_joint_velocity
        assert cfg.actions.joint_pos.torque_fraction == cfg.actions.joint_pos.target_velocity_fraction == .98
        assert cfg.scene.robot.actuators["waist_pitch_roll"].stiffness == 60.
        assert cfg.observations.policy.joint_vel.func is policy_joint_velocity
        assert cfg.observations.policy.actions.func is policy_last_action
    if task in WYS_PLAY_FOR.values():
        check_wys_runner(agent, v4=v4, v5=v5)
        assert cfg.scene.num_envs == 32 and cfg.episode_length_s == 40.0
        assert not cfg.wys_fpm_train and not cfg.observations.policy.enable_corruption
        assert cfg.scene.terrain.max_init_terrain_level is None
        assert cfg.events.wys_drift.params["limit"] == 0.
        assert cfg.events.physics_material.params["static_friction_range"] == (1., 1.2)
        assert cfg.events.physics_material.params["dynamic_friction_range"] == (.8, 1.)
        for name in ("gravity_assist", "push_robot", "actuator_pd_gains", "joint_friction", "constant_disturbance"):
            assert getattr(cfg.events, name) is None
        cmd = cfg.commands.base_velocity
        assert cmd.resampling_time_range == (1e9, 1e9) and not cmd.heading_command
        assert cmd.rel_heading_envs == cmd.heading_control_stiffness == 0.
        print(task, "OK")
        continue
    if task in WYS_PLAY_FOR:
        check_wys_runner(agent, v4=v4, v5=v5)
        from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2.agents.rsl_rl_ppo_cfg import X2RoughRunnerCfg
        assert X2RoughRunnerCfg().algorithm.entropy_coef == .008
    else:
        assert (agent.max_iterations, agent.save_interval, agent.algorithm.entropy_coef) == (3000, 50, .008), task
    visual = task in (TASK, CREF_TASK)
    flat = task == "X2-Velocity-Flat-v0"
    assert (getattr(cfg.scene, "depth_camera", None) is not None) == visual
    assert hasattr(cfg.observations, "depth") == visual
    assert agent.obs_groups["actor"] == (["policy", "depth"] if visual else ["policy"])
    assert agent.obs_groups["critic"] == ["critic"]
    policy = cfg.observations.policy
    assert getattr(policy, "height_scan", None) is None
    for group in (policy, cfg.observations.critic):
        assert (getattr(group, "foothold_scan", None) is not None) == (task in WYS_PLAY_FOR), task
    drift = getattr(cfg.events, "wys_drift", None)
    assert (drift is not None) == (task in WYS_PLAY_FOR), task
    if task in WYS_PLAY_FOR:
        from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_events import reset_wys_drift
        from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_observations import wys_foothold_scan
        for group, z in ((policy, True), (cfg.observations.critic, False)):
            scan = group.foothold_scan
            assert scan.func is wys_foothold_scan and scan.clip == (-1., 1.)
            assert scan.params == {"include_z": z, "alignment": "full"}
        noise = policy.foothold_scan.noise
        assert (noise.n_min, noise.n_max, noise.operation) == (-.1, .1, "add")
        assert cfg.observations.critic.foothold_scan.noise is None
        assert drift.func is reset_wys_drift and drift.mode == "reset"
        assert drift.params["limit"] == 0.05
        external = getattr(cfg.events, "constant_disturbance", None)
        if external is None:
            external = cfg.events.base_external_force_torque
        else:
            assert cfg.events.base_external_force_torque is None
        assert external.params["asset_cfg"].body_names == "pelvis"
        from isaaclab.envs import mdp
        critic = cfg.observations.critic
        for name, func, scale in (("base_lin_vel", mdp.base_lin_vel, 1.0),
                                  ("base_ang_vel", mdp.base_ang_vel, 0.2),
                                  ("joint_vel", mdp.joint_vel_rel, 0.05)):
            term = getattr(critic, name, None)
            assert term is not None and term.func is func, f"Missing or incorrect critic.{name}"
            assert (1.0 if term.scale is None else term.scale) == scale, name
            assert term.noise is None, name
        for group in (policy, critic):
            term = group.actions
            assert term.func is (policy_last_action if v4 and group is policy else mdp.last_action)
            assert term.clip == (-10., 10.)
            assert term.noise is None and term.scale in (None, 1.)
        assert policy.base_lin_vel is not None
        assert policy.base_ang_vel.scale == 0.2
        assert policy.joint_vel.scale == 0.05
        assert policy.enable_corruption and not cfg.observations.critic.enable_corruption
        assert cfg.commands.base_velocity.ranges.lin_vel_y == (-0.5, 0.5)
    else:
        assert policy.base_lin_vel is None
    assert (cfg.scene.terrain.terrain_type == "plane") == flat
    assert (cfg.scene.height_scanner is None) == flat
    assert (cfg.observations.critic.height_scan is None) == flat
    assert (cfg.curriculum.terrain_levels is None) == flat
    if task in WYS_PLAY_FOR:
        for name in ("physics_material", "add_base_mass", "base_com", "default_joint_pos_offset",
                     "actuator_pd_gains", "joint_friction"):
            assert getattr(cfg.events, name).mode == "startup", name
    else:
        assert cfg.events.add_base_mass is None and cfg.events.base_com is None
    assert (agent.class_name == "CReFNotImplemented") == (task == CREF_TASK)
    print(task, "OK")
