"""Keep terrain material and collision settings common to all X2 tasks."""
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import MySceneCfg

ROUGH = MySceneCfg().terrain
FLAT = ROUGH.replace(terrain_type="plane", terrain_generator=None, max_init_terrain_level=None)
