from isaaclab.utils.configclass import configclass
from ...mdp.curriculum import FlatCurriculumCfg
from ...terrain.terrain_cfg import FLAT
from ...velocity_env_cfg import VelocityEnvCfg


@configclass
class X2FlatEnvCfg(VelocityEnvCfg):
    curriculum: FlatCurriculumCfg = FlatCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain = FLAT.copy()
        self.scene.height_scanner = None
        self.observations.critic.height_scan = None
