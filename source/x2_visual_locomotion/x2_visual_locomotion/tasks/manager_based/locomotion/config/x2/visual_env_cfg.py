import math

from isaaclab.sensors import RayCasterCameraCfg, patterns
from isaaclab.utils.configclass import configclass
from x2_visual_locomotion.assets.x2_ultra import TORSO
from ...velocity_env_cfg import X2SceneCfg
from ...mdp.observations import MAX_DEPTH, X2VisualObservationsCfg
from .rough_env_cfg import X2RoughEnvCfg


HALF_PITCH = math.radians(25)

@configclass
class X2VisualSceneCfg(X2SceneCfg):
    depth_camera = RayCasterCameraCfg(
        prim_path=TORSO,
        mesh_prim_paths=["/World/ground"],
        offset=RayCasterCameraCfg.OffsetCfg(
            pos=(0.10, 0.0, 0.20),
            rot=(0.0, math.sin(HALF_PITCH), 0.0, math.cos(HALF_PITCH)),
            convention="world",
        ),
        pattern_cfg=patterns.PinholeCameraPatternCfg(
            width=64, height=48, focal_length=10.0, horizontal_aperture=19.0,
        ),
        update_period=0.05,
        max_distance=MAX_DEPTH,
        depth_clipping_behavior="max",
    )


@configclass
class X2VisualEnvCfg(X2RoughEnvCfg):
    scene: X2VisualSceneCfg = X2VisualSceneCfg(num_envs=64, env_spacing=2.5, lazy_sensor_update=False)
    observations: X2VisualObservationsCfg = X2VisualObservationsCfg()
