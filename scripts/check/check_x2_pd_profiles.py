"""Compare the 31 nominal X2 PD gains without starting a simulator."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/x2_visual_locomotion"))
from x2_visual_locomotion.assets import x2_ultra_v140_cfg as asset
from x2_visual_locomotion.assets.x2_ultra import ROBOT

# Expected V1 (saved env.yaml) and V3 (LOCOMOTION_DEFAULT with unchanged head).
EXPECTED = {
    "hip_pitch": (80, 4.5, 120, 5),
    "hip_roll": (80, 4.5, 100, 4),
    "hip_yaw": (80, 4.5, 100, 4),
    "knee": (80, 4.5, 150, 5),
    "ankle_pitch": (40, 3, 40, 2),
    "ankle_roll": (30, 3, 40, 2),
    "waist_yaw": (80, 4.5, 40.1792, 2.5579),
    "waist_pitch": (60, 4.5, 200, 2),
    "waist_roll": (60, 4.5, 200, 2),
    "shoulder_pitch": (30, 1.5, 50, 3),
    "shoulder_roll": (30, 1.5, 50, 3),
    "shoulder_yaw": (20, 1.5, 50, 3),
    "elbow": (20, 1.5, 50, 3),
    "wrist_yaw": (20, 1.5, 20, 2),
    "wrist_pitch": (5, .45, 20, 2),
    "wrist_roll": (5, .45, 20, 2),
    "head_pitch": (2, .2, 2, .2),
    "head_yaw": (2, .2, 2, .2),
}


def resolve(value, name):
    if not isinstance(value, dict):
        return value
    matches = [v for pattern, v in value.items() if re.fullmatch(pattern, name)]
    assert len(matches) == 1, (name, matches)
    return matches[0]


def check():
    v1 = asset.X2_ULTRA_V140_V1_PD_CFG
    v3 = asset.X2_ULTRA_V140_CFG
    assert ROBOT is v3 and v1 is not v3
    assert set(v1.actuators) == set(v3.actuators)
    for key, a in v1.actuators.items():
        b = v3.actuators[key]
        assert a is not b, key
        assert a.replace(stiffness=b.stiffness, damping=b.damping).to_dict() == b.to_dict(), key
    assert v1.replace(actuators=v3.actuators).to_dict() == v3.to_dict()
    count = 0
    for joint, expected in EXPECTED.items():
        prefixes = ("",) if joint.startswith(("waist_", "head_")) else ("left_", "right_")
        for prefix in prefixes:
            name = prefix + joint + "_joint"
            actual = []
            for cfg in (v1, v3):
                groups = [a for a in cfg.actuators.values()
                          if any(re.fullmatch(p, name) for p in a.joint_names_expr)]
                assert len(groups) == 1, name
                actual.extend(resolve(x, name) for x in (groups[0].stiffness, groups[0].damping))
            assert tuple(actual) == expected, (name, actual, expected)
            count += 1
    assert count == 31
    print("X2 V1 / V3 PD OK (31 joints), non-PD settings match, default remains V3")


if __name__ == "__main__":
    check()
