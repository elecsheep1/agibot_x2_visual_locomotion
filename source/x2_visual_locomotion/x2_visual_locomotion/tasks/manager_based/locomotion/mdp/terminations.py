import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import TerminationsCfg


def nan_physics_state(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate environments with non-finite physics states."""

    # -- Get robot articulation data
    data = env.scene[asset_cfg.name].data

    # -- Check root position
    bad = ~torch.isfinite(
        data.root_pos_w.torch
    ).all(dim=-1)

    # -- Check root linear velocity
    bad |= ~torch.isfinite(
        data.root_lin_vel_b.torch
    ).all(dim=-1)

    # -- Check joint positions
    bad |= ~torch.isfinite(
        data.joint_pos.torch
    ).all(dim=-1)

    # -- Check joint velocities
    bad |= ~torch.isfinite(
        data.joint_vel.torch
    ).all(dim=-1)

    return bad


@configclass
class X2TerminationsCfg(TerminationsCfg):
    def __post_init__(self):
        self.base_contact.params["sensor_cfg"].body_names = "pelvis|torso_link"
