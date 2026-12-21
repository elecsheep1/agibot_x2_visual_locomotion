"""Reserved single-stage CReF interface. No CReF implementation yet."""
from isaaclab.utils.configclass import configclass
from .rsl_rl_ppo_cfg import X2RunnerCfg


@configclass
class X2CReFRunnerCfg(X2RunnerCfg):
    experiment_name = "x2_velocity_cref"
    # Prevent external runners from silently training the baseline MLP.
    class_name = "CReFNotImplemented"
    obs_groups = {"actor": ["policy", "depth"], "critic": ["critic"]}
