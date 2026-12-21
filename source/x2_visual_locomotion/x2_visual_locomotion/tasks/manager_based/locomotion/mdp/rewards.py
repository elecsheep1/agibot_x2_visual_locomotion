import torch

from isaaclab.managers import (
    RewardTermCfg,
    SceneEntityCfg,
)
from isaaclab.utils.configclass import configclass
from isaaclab_tasks.manager_based.locomotion.velocity import mdp
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
    RewardsCfg,
)


def stand_still_nominal_pose(
    env,
    command_name: str,
    threshold: float,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward proximity to the nominal pose under near-zero velocity commands."""

    # -- Get robot articulation
    robot = env.scene[asset_cfg.name]

    # -- Get velocity commands
    cmd = env.command_manager.get_command(
        command_name
    )

    # -- Detect standing commands
    standing = (
        torch.linalg.vector_norm(
            cmd[:, :2],
            dim=1,
        ) < threshold
    ) & (
        cmd[:, 2].abs() < threshold
    )

    # -- Compute joint position deviations
    delta = (
        robot.data.joint_pos.torch
        - robot.data.default_joint_pos.torch
    )

    # -- Compute L1 posture error
    error = delta.abs().sum(dim=1)

    # -- Reward nominal standing posture
    return torch.exp(-error / std) * standing.float()


def action_rate_l2_bounded(
    env,
    max_delta: float = 5.0,
) -> torch.Tensor:
    """Penalize squared action changes with a per-joint bound."""

    # -- Compute action differences
    delta = (
        env.action_manager.action
        - env.action_manager.prev_action
    )

    # -- Replace invalid action differences
    delta = torch.nan_to_num(
        delta,
        nan=max_delta,
        posinf=max_delta,
        neginf=-max_delta,
    )

    # -- Bound per-joint action differences
    delta = delta.clamp(
        -max_delta,
        max_delta,
    )

    # -- Compute squared action rate penalty
    return delta.square().sum(dim=1)


def upright_posture(
    env,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    std: float = 0.06,
) -> torch.Tensor:
    """Reward root height above the lower foot link."""

    # -- Get robot articulation
    robot = env.scene[asset_cfg.name]

    # -- Get foot link heights in the world frame
    foot_z = robot.data.body_pos_w.torch[
        :, asset_cfg.body_ids, 2
    ]

    # -- Compute root height relative to the lower foot
    height = (
        robot.data.root_pos_w.torch[:, 2]
        - foot_z.amin(dim=1)
    )

    # -- Penalize insufficient root height
    deficit = (
        target_height - height
    ).clamp_min(0.0)

    # -- Compute exponential posture reward
    return torch.exp(
        -deficit.square() / std**2
    )


@configclass
class X2RewardsCfg(RewardsCfg):
    termination = RewardTermCfg(func=mdp.is_terminated, weight=-200.0)

    def __post_init__(self):
        self.undesired_contacts = None
        self.feet_air_time.func = mdp.feet_air_time_positive_biped
        self.feet_air_time.params["sensor_cfg"].body_names = ".*_ankle_roll_link"
        self.feet_air_time.params["threshold"] = 0.4
        self.feet_air_time.weight = 0.25
        self.flat_orientation_l2.weight = -1.0
        self.dof_pos_limits.weight = -1.0



