from isaaclab.utils.configclass import configclass
from ...velocity_env_cfg import VelocityEnvCfg


@configclass
class X2RoughEnvCfg(VelocityEnvCfg):
    """Blind actor with privileged terrain heights available to the critic."""
