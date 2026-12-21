import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import sample_uniform
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import EventsCfg


def randomize_joint_default_pos(
    env,
    env_ids: torch.Tensor | None,
    position_range: tuple[float, float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Randomize default joint positions within soft joint limits."""

    # -- Get articulation data
    data = env.scene[asset_cfg.name].data

    # -- Get default joint positions
    default = data.default_joint_pos.torch

    # -- Resolve environment indices
    if env_ids is None:
        env_ids = torch.arange(
            default.shape[0],
            device=default.device,
        )
    else:
        env_ids = torch.as_tensor(
            env_ids,
            dtype=torch.long,
            device=default.device,
        )

    # -- Sample independent joint position offsets
    offsets = sample_uniform(
        position_range[0],
        position_range[1],
        (env_ids.numel(), default.shape[1]),
        default.device,
    )

    # -- Get soft joint position limits
    limits = data.soft_joint_pos_limits.torch[env_ids]

    # -- Apply offsets and enforce soft joint limits
    default[env_ids] = torch.clamp(
        default[env_ids] + offsets,
        limits[..., 0],
        limits[..., 1],
    )


@configclass
class X2EventsCfg(EventsCfg):
    base_com = None
    add_base_mass = None

    def __post_init__(self):
        self.base_external_force_torque.params["asset_cfg"].body_names = "pelvis"
