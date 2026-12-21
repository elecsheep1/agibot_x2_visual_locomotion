import torch

from isaaclab.utils.configclass import configclass
from isaaclab_tasks.manager_based.locomotion.velocity.mdp.curriculums import (
    terrain_levels_vel,
)
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
    CurriculumCfg,
)


def terrain_levels_vel_after_step(
    env,
    env_ids,
) -> torch.Tensor:
    """Update terrain levels only for environments that have taken a step."""

    # -- Resolve environment indices
    if env_ids is None or isinstance(env_ids, slice):
        ids = torch.arange(
            env.num_envs,
            device=env.device,
        )

        if env_ids is not None:
            ids = ids[env_ids]

    else:
        ids = torch.as_tensor(
            env_ids,
            device=env.device,
            dtype=torch.long,
        )

    # -- Select environments that have executed control steps
    active_ids = ids[
        env.episode_length_buf[ids] > 0
    ]

    # -- Preserve terrain levels during zero-step resets
    if active_ids.numel() == 0:
        return env.scene.terrain.terrain_levels.float().mean()

    # -- Apply the original Isaac Lab terrain curriculum
    return terrain_levels_vel(
        env,
        active_ids,
    )


@configclass
class FlatCurriculumCfg(CurriculumCfg):
    terrain_levels = None
