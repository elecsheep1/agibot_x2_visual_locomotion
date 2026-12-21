"""Velocity command generators and configurations for X2 locomotion."""

import torch

from isaaclab.envs.mdp.commands.commands_cfg import (
    UniformVelocityCommandCfg,
)
from isaaclab.utils.configclass import configclass
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
    CommandsCfg,
)


def make_turn_in_place_command(cfg, env):
    """Create a turn-in-place command after simulator initialization."""

    from isaaclab.envs.mdp.commands.velocity_command import (
        UniformVelocityCommand,
    )

    class TurnInPlaceVelocityCommand(UniformVelocityCommand):
        """Uniform velocity command with turn-in-place sampling."""

        def __init__(self, cfg, env):
            super().__init__(cfg, env)

            # -- Per-environment turn-in-place mask
            self.is_turning_env = torch.zeros_like(
                self.is_standing_env
            )

        def _resample_command(self, env_ids):
            """Resample velocity and turn-in-place commands."""

            # -- Sample standard velocity commands
            super()._resample_command(env_ids)

            # -- Sample turn-in-place environments
            random_values = torch.rand(
                len(env_ids),
                device=self.device,
            )

            self.is_turning_env[env_ids] = (
                random_values < self.cfg.rel_turning_envs
            )

        def _update_command(self):
            """Apply heading control and turn-in-place constraints."""

            # -- Update heading and standing commands
            super()._update_command()

            # -- Disable planar velocity for turning environments
            self.vel_command_b[self.is_turning_env, :2] = 0.0

    # -- Create command term
    return TurnInPlaceVelocityCommand(cfg, env)


@configclass
class TurnInPlaceVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration for turn-in-place velocity commands."""

    # -- Lazy command creation
    class_type: str = (
        f"{__name__}:make_turn_in_place_command"
    )

    # -- Probability of sampling turn-in-place commands
    rel_turning_envs: float = 0.0


@configclass
class X2CommandsCfg(CommandsCfg):
    """Use Isaac Lab's uniform body velocity and heading commands."""
