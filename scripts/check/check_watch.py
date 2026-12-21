"""Check Watch Your Step elevation map."""

import sys
from pathlib import Path

import torch

from isaaclab_tasks.utils import load_cfg_from_registry
from isaaclab.sensors.ray_caster.patterns.patterns import grid_pattern

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT / "source/x2_visual_locomotion"),
)

from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import WYS_TASK


env_cfg = load_cfg_from_registry(
    WYS_TASK,
    "env_cfg_entry_point",
)

scanner = env_cfg.scene.height_scanner
pattern = scanner.pattern_cfg

print("========== Scanner Configuration ==========")
print("Prim path:", scanner.prim_path)
print("Resolution:", pattern.resolution)
print("Size:", pattern.size)
print("Ordering:", pattern.ordering)
print("Alignment:", scanner.ray_alignment)

ray_starts, ray_directions = grid_pattern(
    pattern,
    device="cpu",
)

print("\n========== Ray Pattern ==========")
print("Ray starts shape:", ray_starts.shape)
print("Ray directions shape:", ray_directions.shape)

print("\n========== Ray Positions ==========")

print("First ray:", ray_starts[0])
print("Center ray:", ray_starts[346])
print("Forward ray:", ray_starts[347])
print("Left ray:", ray_starts[379])
print("Last ray:", ray_starts[692])

print("Ray direction:", ray_directions[0])

assert ray_starts.shape == (693, 3)
assert ray_directions.shape == (693, 3)

assert scanner.ray_alignment == "yaw"
assert pattern.ordering == "xy"

assert torch.allclose(
    ray_starts[346],
    torch.tensor([0.0, 0.0, 0.0]),
    atol=1e-6,
)

assert torch.allclose(
    ray_starts[347],
    torch.tensor([0.05, 0.0, 0.0]),
    atol=1e-6,
)

assert torch.allclose(
    ray_starts[379],
    torch.tensor([0.0, 0.05, 0.0]),
    atol=1e-6,
)

assert torch.allclose(
    ray_directions,
    torch.tensor([0.0, 0.0, -1.0]).expand_as(ray_directions),
)

print("\nElevation map ray pattern OK")