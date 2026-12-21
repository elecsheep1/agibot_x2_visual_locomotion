"""Termination configuration for Watch Your Step locomotion."""

from isaaclab.managers import TerminationTermCfg
from isaaclab.utils.configclass import configclass
from isaaclab_tasks.manager_based.locomotion.velocity import mdp

from ..terminations import nan_physics_state


@configclass
class WYSTerminationsCfg:
    """Termination conditions for Watch Your Step locomotion."""

    # -- Episode time limit
    time_out = TerminationTermCfg(
        func=mdp.time_out,
        time_out=True,
    )

    # -- Excessive base inclination
    bad_orientation = TerminationTermCfg(
        func=mdp.bad_orientation,
        params={
            "limit_angle": 0.7,
        },
    )

    # -- Non-finite physics states
    nan_state = TerminationTermCfg(
        func=nan_physics_state,
    )