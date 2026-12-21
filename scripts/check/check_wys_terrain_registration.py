"""Verify WYS terrain selection and configuration isolation without launching PhysX."""
import sys
from pathlib import Path

from isaaclab_tasks.utils import load_cfg_from_registry

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import TASKS, WYS_TASK
from x2_visual_locomotion.tasks.manager_based.locomotion.terrain.wys_terrain_cfg import WYS_TRAINING_TERRAINS_CFG


def load(task):
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    cfg.validate()
    return cfg


def check():
    template = WYS_TRAINING_TERRAINS_CFG
    cfg = load(WYS_TASK)
    terrain = cfg.scene.terrain
    gen = terrain.terrain_generator
    assert terrain.terrain_type == "generator" and terrain.max_init_terrain_level == 2
    assert "pxr" not in sys.modules, "USD imported before SimulationApp. Defer TerrainGenerator via class_type."
    from x2_visual_locomotion.tasks.manager_based.locomotion.terrain.generator import SeededTerrainGenerator
    assert gen.class_type == f"{SeededTerrainGenerator.__module__}:SeededTerrainGenerator"
    assert gen is not template, "Use WYS_TRAINING_TERRAINS_CFG.copy()"
    assert gen.to_dict() == template.to_dict()
    assert tuple(gen.sub_terrains) == tuple(template.sub_terrains) and len(gen.sub_terrains) == 9
    assert (gen.num_rows, gen.num_cols) == (10, 20) and gen.curriculum and gen.seed is None
    assert cfg.curriculum.terrain_levels and cfg.curriculum.gravity_offset_level and cfg.events.gravity_assist
    print("WYS 10 x 20 training terrain, initial cap and curriculum OK")
    # Mimic small test runs and ensure nested parameters remain independent.
    gen.num_rows, gen.num_cols = 2, 4
    gen.sub_terrains["pit"].gap_depth = 9.
    for other in (template, load(WYS_TASK).scene.terrain.terrain_generator):
        assert (other.num_rows, other.num_cols) == (10, 20)
        assert other.sub_terrains["pit"].gap_depth == 1.
    print("WYS template and instance isolation OK")
    for task in TASKS:
        if task == WYS_TASK:
            continue
        other = load(task).scene.terrain
        g = other.terrain_generator
        if task == "X2-Velocity-Flat-v0":
            assert other.terrain_type == "plane" and g is None
        else:
            assert other.terrain_type == "generator" and g.class_type is not SeededTerrainGenerator
            assert len(g.sub_terrains) == 6 and "pit" not in g.sub_terrains
            assert (g.num_rows, g.num_cols) == (10, 20)
        print(task, "terrain isolation OK")


if __name__ == "__main__":
    check()
