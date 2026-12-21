"""Shared velocity task. Only the visual variant instantiates a camera."""
from isaaclab.utils.configclass import configclass
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg, MySceneCfg

from x2_visual_locomotion.assets.x2_ultra import PELVIS, ROBOT
from .mdp.commands import X2CommandsCfg
from .mdp.events import X2EventsCfg
from .mdp.observations import X2BlindObservationsCfg
from .mdp.rewards import X2RewardsCfg
from .mdp.terminations import X2TerminationsCfg
from .terrain.terrain_cfg import ROUGH


@configclass
class X2SceneCfg(MySceneCfg):
    robot = ROBOT.replace(prim_path="{ENV_REGEX_NS}/Robot")
    terrain = ROUGH


@configclass
class VelocityEnvCfg(LocomotionVelocityRoughEnvCfg):
    scene: X2SceneCfg = X2SceneCfg(num_envs=64, env_spacing=2.5)
    observations: X2BlindObservationsCfg = X2BlindObservationsCfg()
    rewards: X2RewardsCfg = X2RewardsCfg()
    events: X2EventsCfg = X2EventsCfg()
    commands: X2CommandsCfg = X2CommandsCfg()
    terminations: X2TerminationsCfg = X2TerminationsCfg()

    def __post_init__(self):
        super().__post_init__()
        if self.scene.height_scanner is not None:
            self.scene.height_scanner.prim_path = PELVIS
        self.actions.joint_pos.scale = 0.25
