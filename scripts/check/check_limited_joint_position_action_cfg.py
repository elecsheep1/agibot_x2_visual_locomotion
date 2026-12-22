"""Validate the position action configuration without loading the simulator."""
import sys
from pathlib import Path

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.actions_cfg import (
    LimitedJointPositionActionCfg,
)


def check():
    cfg = LimitedJointPositionActionCfg(asset_name="robot", joint_names=[".*"], scale=0.25)
    cfg.validate()
    assert isinstance(cfg, JointPositionActionCfg)
    assert cfg.class_type == (
        "x2_visual_locomotion.tasks.manager_based.locomotion.mdp.actions:LimitedJointPositionAction"
    )
    assert cfg.asset_name == "robot" and cfg.joint_names == [".*"]
    assert cfg.scale == 0.25 and cfg.use_default_offset and cfg.clip is None
    assert cfg.target_velocity_fraction == cfg.torque_fraction == 0.98
    flags = ("average_joint_velocity", "average_last_action", "track_frequency", "track_substep_torque")
    for name in flags:
        other = cfg.replace(**{name: False})
        assert getattr(other, name) is False
        assert all(getattr(other, k) is True for k in flags if k != name)
        assert getattr(cfg, name) is True
    assert cfg.copy().to_dict() == cfg.to_dict()
    print("Action defaults, class path and independent switches OK")

    for name in ("target_velocity_fraction", "torque_fraction"):
        for value in (0.01, 0.5, 1.0):
            cfg.replace(**{name: value}).check_limits()
        for value in (-0.1, 0.0, 1.01, float("nan")):
            try:
                cfg.replace(**{name: value})
            except ValueError as exc:
                assert name in str(exc)
            else:
                raise AssertionError(f"Accepted {name}={value}")
    print("Velocity and torque fractions OK")


if __name__ == "__main__":
    check()
