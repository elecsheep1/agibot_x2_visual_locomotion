from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.utils.configclass import configclass


@configclass
class LimitedJointPositionActionCfg(JointPositionActionCfg):
    """Joint position targets with rate and PD torque limits."""

    class_type: type | str = (
        "x2_visual_locomotion.tasks.manager_based.locomotion."
        "mdp.actions:LimitedJointPositionAction"
    )

    # -- Actor observation averaging
    average_joint_velocity: bool = True
    average_last_action: bool = True

    # -- Target velocity and PD torque limits
    target_velocity_fraction: float = 0.98
    torque_fraction: float = 0.98

    # -- Diagnostics
    track_lateral: bool = False
    track_frequency: bool = True
    track_substep_torque: bool = True

    def check_limits(self):
        """Validate velocity and torque fractions."""

        for name in (
            "target_velocity_fraction",
            "torque_fraction",
        ):
            value = getattr(self, name)

            if not 0.0 < value <= 1.0:
                raise ValueError(
                    f"{name} must be in (0, 1], got {value}"
                )

    def __post_init__(self):
        self.check_limits()
