import math

from isaaclab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    SceneEntityCfg,
)
from isaaclab.utils.configclass import configclass
from isaaclab_tasks.manager_based.locomotion.velocity import mdp
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
    CurriculumCfg,
)

from x2_visual_locomotion.assets.x2_ultra import TORSO

from .rough_env_cfg import X2RoughEnvCfg
from ...mdp.commands import (
    TurnInPlaceVelocityCommandCfg,
    X2CommandsCfg,
)
from ...mdp.curriculum import terrain_levels_vel_after_step
from ...mdp.events import (
    X2EventsCfg,
    randomize_joint_default_pos,
)
from ...mdp.wys.wys_events import (
    reset_wys_drift,
    reset_wys_prediction_cache,
    wys_apply_gravity_compensation,
    wys_gravity_offset_level,
)
from ...mdp.wys.wys_observations import X2WatchYourStepObservationsCfg
from ...mdp.wys.wys_rewards import WYSRewardsCfg
from ...mdp.wys.wys_terminations import WYSTerminationsCfg
from ...terrain.wys_terrain_cfg import WYS_TRAINING_TERRAINS_CFG


# -- X2 leg joints for domain randomization
LEG_JOINTS = [
    ".*_hip_yaw_joint",
    ".*_hip_roll_joint",
    ".*_hip_pitch_joint",
    ".*_knee_joint",
    ".*_ankle_pitch_joint",
    ".*_ankle_roll_joint",
]


@configclass
class WYSCommandsCfg(X2CommandsCfg):
    """Velocity commands for Watch Your Step training."""

    # -- Base velocity commands
    base_velocity = TurnInPlaceVelocityCommandCfg(
        asset_name="robot",

        # -- Command resampling
        resampling_time_range=(10.0, 10.0),

        # -- Command sampling probabilities
        rel_standing_envs=0.02,
        rel_turning_envs=0.02,
        rel_heading_envs=1.0,

        # -- Heading control
        heading_command=True,
        heading_control_stiffness=0.5,

        # -- Command visualization
        debug_vis=True,

        # -- Velocity and heading ranges
        ranges=TurnInPlaceVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0),
            lin_vel_y=(-0.5, 0.5),
            ang_vel_z=(-1.0, 1.0),
            heading=(-math.pi, math.pi),
        ),
    )


@configclass
class WYSCurriculumCfg(CurriculumCfg):
    """Terrain curriculum and gravity assistance for WYS."""

    # -- Terrain curriculum after valid control steps
    terrain_levels = CurriculumTermCfg(
        func=terrain_levels_vel_after_step,
    )

    # -- Gravity assistance statistics
    gravity_offset_level = CurriculumTermCfg(
        func=wys_gravity_offset_level,
        params={
            "init_offset": 0.5,
            "cutoff_level": 4.0,
        },
    )


@configclass
class WYSEventsCfg(X2EventsCfg):
    """WYS-specific randomization events for X2."""

    # -- Randomize rigid body materials at startup
    physics_material = EventTermCfg(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=".*",
            ),
            "static_friction_range": (0.3, 1.6),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.5),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )

    # -- Randomize all rigid body masses at startup
    add_base_mass = EventTermCfg(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=".*",
            ),
            "mass_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )

    # -- Randomize torso center of mass at startup
    base_com = EventTermCfg(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names="torso_link",
            ),
            "com_range": {
                "x": (-0.05, 0.05),
                "y": (-0.05, 0.05),
                "z": (-0.05, 0.05),
            },
        },
    )

    # -- Randomize default joint positions at startup
    default_joint_pos_offset = EventTermCfg(
        func=randomize_joint_default_pos,
        mode="startup",
        params={
            "position_range": (-0.01, 0.01),
        },
    )

    # -- Randomize leg actuator PD gains at startup
    actuator_pd_gains = EventTermCfg(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=LEG_JOINTS,
            ),
            "stiffness_distribution_params": (0.95, 1.05),
            "damping_distribution_params": (0.95, 1.05),
            "operation": "scale",
            "distribution": "uniform",
        },
    )

    # -- Randomize leg joint friction at startup
    joint_friction = EventTermCfg(
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=LEG_JOINTS,
            ),
            "friction_distribution_params": (-0.05, 0.05),
            "operation": "add",
            "distribution": "uniform",
        },
    )

    # -- Terrain-dependent gravity assistance
    gravity_assist = EventTermCfg(
        func=wys_apply_gravity_compensation,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names="torso_link",
            ),
            "init_offset": 0.5,
            "cutoff_level": 4.0,
        },
    )

    # -- Apply a constant pelvis disturbance per episode
    constant_disturbance = EventTermCfg(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names="pelvis",
            ),
            "force_range": (-7.0, 7.0),
            "torque_range": (0.0, 0.0),
        },
    )

    # -- Randomize initial root pose and velocity
    reset_base = EventTermCfg(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "yaw": (-3.14, 3.14),
            },
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.3, 0.3),
                "z": (-0.2, 0.2),
                "roll": (-0.5, 0.5),
                "pitch": (-0.5, 0.5),
                "yaw": (-0.2, 0.2),
            },
        },
    )

    # -- Reset joints to the randomized default pose
    reset_robot_joints = EventTermCfg(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (1.0, 1.0),
            "velocity_range": (-1.0, 1.0),
        },
    )

    # -- Apply periodic root velocity perturbations
    push_robot = EventTermCfg(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(4.0, 4.0),
        params={
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.2, 0.2),
                "roll": (-0.52, 0.52),
                "pitch": (-0.52, 0.52),
                "yaw": (-0.78, 0.78),
            },
        },
    )

    # -- Invalidate WYS foothold predictions on reset
    wys_prediction_cache = EventTermCfg(
        func=reset_wys_prediction_cache,
        mode="reset",
    )

    # -- Per-episode elevation map drift
    wys_drift = EventTermCfg(
        func=reset_wys_drift,
        mode="reset",
        params={
            "limit": 0.05,
        },
    )


@configclass
class X2WatchYourStepEnvCfg(X2RoughEnvCfg):
    """Watch Your Step locomotion environment for X2."""

    # -- WYS checkpoint and foot prediction
    wys_ppo_checkpoint: str | None = None       # PPO 恢复路径

    wys_fpm_train: bool = True                  # 是否允许在线训练

    wys_resume_steps: int = 0                   # 恢复的 Supervisor 计数

    wys_resume_model: str | None = None         # 对应 FPM 路径

    # -- Commands
    commands: WYSCommandsCfg = WYSCommandsCfg()

    # -- Observations
    observations: X2WatchYourStepObservationsCfg = (
        X2WatchYourStepObservationsCfg()
    )

    # -- Rewards
    rewards: WYSRewardsCfg = WYSRewardsCfg()

    # -- Terminations
    terminations: WYSTerminationsCfg = WYSTerminationsCfg()

    # -- Events
    events: WYSEventsCfg = WYSEventsCfg()

    # -- Curriculum
    curriculum: WYSCurriculumCfg = WYSCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()

        # -- Replace the inherited external force event
        self.events.base_external_force_torque = None

        # -- WYS training terrain
        self.scene.terrain.terrain_generator = (
            WYS_TRAINING_TERRAINS_CFG.copy()
        )

        # -- Terrain curriculum
        self.scene.terrain.max_init_terrain_level = 2

        # -- Elevation map
        height_scanner = self.scene.height_scanner

        # -- Sensor attachment
        height_scanner.prim_path = TORSO

        # -- Grid pattern
        height_scanner.pattern_cfg.resolution = 0.05
        height_scanner.pattern_cfg.size = [1.6, 1.0]
        height_scanner.pattern_cfg.ordering = "xy"

        # -- Ray alignment
        height_scanner.ray_alignment = "yaw"
        height_scanner.debug_vis = False


@configclass
class X2WatchYourStepPlayEnvCfg(X2WatchYourStepEnvCfg):
    """WYS evaluation with fixed commands and no training disturbances."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.episode_length_s = 40.0
        self.scene.terrain.max_init_terrain_level = None
        self.wys_fpm_train = False
        self.observations.policy.enable_corruption = False
        self.events.wys_drift.params["limit"] = 0.0
        self.events.gravity_assist = None
        self.events.push_robot = None
        self.events.actuator_pd_gains = None
        self.events.joint_friction = None
        self.events.constant_disturbance = None
        self.events.physics_material.params.update(
            static_friction_range=(1.0, 1.2), dynamic_friction_range=(0.8, 1.0)
        )
        cmd = self.commands.base_velocity
        cmd.resampling_time_range = (1e9, 1e9)
        cmd.heading_command = False
        cmd.rel_heading_envs = 0.0
        cmd.heading_control_stiffness = 0.0


def _configure_limited(cfg, *, average):
    """Use the same action and actor contracts for training and playback."""
    from x2_visual_locomotion.assets.x2_ultra_v140_cfg import X2_ULTRA_V140_V1_PD_CFG
    from ...mdp.actions_cfg import LimitedJointPositionActionCfg
    from ...mdp.observations import policy_joint_velocity, policy_last_action

    cfg.scene.robot = X2_ULTRA_V140_V1_PD_CFG.replace(prim_path=cfg.scene.robot.prim_path)
    cfg.actions.joint_pos = LimitedJointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True,
        average_joint_velocity=average, average_last_action=average,
        target_velocity_fraction=0.98, torque_fraction=0.98,
        track_frequency=True, track_substep_torque=True, track_lateral=not average,
    )
    if average:
        cfg.observations.policy.joint_vel.func = policy_joint_velocity
        cfg.observations.policy.actions.func = policy_last_action


@configclass
class X2WatchYourStepV4EnvCfg(X2WatchYourStepEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure_limited(self, average=True)


@configclass
class X2WatchYourStepV4PlayEnvCfg(X2WatchYourStepPlayEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure_limited(self, average=True)


@configclass
class X2WatchYourStepV5EnvCfg(X2WatchYourStepEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure_limited(self, average=False)


@configclass
class X2WatchYourStepV5PlayEnvCfg(X2WatchYourStepPlayEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure_limited(self, average=False)
