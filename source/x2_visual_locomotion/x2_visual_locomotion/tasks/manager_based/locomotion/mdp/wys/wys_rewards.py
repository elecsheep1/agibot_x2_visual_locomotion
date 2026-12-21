"""Reward configuration for Watch Your Step locomotion."""

from isaaclab.managers import (
    RewardTermCfg,
    SceneEntityCfg,
)
from isaaclab.utils.configclass import configclass
from isaaclab_tasks.manager_based.locomotion.velocity import mdp

from ..rewards import (
    stand_still_nominal_pose,
    action_rate_l2_bounded,
    upright_posture,
)


@configclass
class WYSRewardsCfg:
    """Reward terms for Watch Your Step locomotion."""

    # -- Track commanded planar linear velocity
    track_lin_vel_xy_exp = RewardTermCfg(
        func=mdp.track_lin_vel_xy_exp,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "std": 0.5,
        },
    )

    # -- Track commanded yaw angular velocity
    track_ang_vel_z_exp = RewardTermCfg(
        func=mdp.track_ang_vel_z_exp,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "std": 0.5,
        },
    )

    # -- Reward nominal posture under standing commands
    stand_still = RewardTermCfg(
        func=stand_still_nominal_pose,
        weight=2.5,
        params={
            "command_name": "base_velocity",
            "threshold": 0.1,
            "std": 2.0,
        },
    )

    # -- Penalize vertical base velocity
    lin_vel_z_l2 = RewardTermCfg(
        func=mdp.lin_vel_z_l2,
        weight=-0.5,
    )

    # -- Penalize roll and pitch angular velocities
    ang_vel_xy_l2 = RewardTermCfg(
        func=mdp.ang_vel_xy_l2,
        weight=-0.05,
    )

    # -- Penalize joint torques
    dof_torques_l2 = RewardTermCfg(
        func=mdp.joint_torques_l2,
        weight=-1.0e-5,
    )

    # -- Penalize joint accelerations
    dof_acc_l2 = RewardTermCfg(
        func=mdp.joint_acc_l2,
        weight=-2.5e-8,
    )

    # -- Penalize bounded action changes
    action_rate_l2 = RewardTermCfg(
        func=action_rate_l2_bounded,
        weight=-0.01,
        params={
            "max_delta": 5.0,
        },
    )

    # -- Penalize undesired non-ankle contacts
    undesired_contacts = RewardTermCfg(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names="(?!.*ankle.*).*",
            ),
            "threshold": 1.0,
        },
    )

    # -- Penalize hip roll and yaw deviations
    joint_deviation_legs = RewardTermCfg(
        func=mdp.joint_deviation_l1,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    ".*_hip_roll_joint",
                    ".*_hip_yaw_joint",
                ],
            ),
        },
    )

    # -- Penalize waist joint deviations
    joint_deviation_waist = RewardTermCfg(
        func=mdp.joint_deviation_l1,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "waist.*",
                ],
            ),
        },
    )

    # -- Penalize arm joint deviations
    joint_deviation_arms = RewardTermCfg(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    ".*_shoulder_.*_joint",
                    ".*_elbow_joint",
                    ".*_wrist_.*",
                ],
            ),
        },
    )

    # -- Reward sufficient root height above the lower foot
    upright_posture = RewardTermCfg(
        func=upright_posture,
        weight=0.25,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=".*_ankle_roll_link",
            ),
            "target_height": 0.55,
            "std": 0.06,
        },
    )

    # -- Penalize premature episode termination
    termination_penalty = RewardTermCfg(
        func=mdp.is_terminated,
        weight=-20.0,
    )