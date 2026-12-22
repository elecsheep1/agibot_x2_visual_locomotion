"""CPU action checks. --torque includes the history and rate regressions."""
import argparse
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.actions_cfg import LimitedJointPositionActionCfg
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.actions import LimitedJointPositionAction

N, J = 4, 31
BUFFERS = ("_intent", "_previous_intent", "_previous_velocity", "_previous_target",
           "_processed_actions", "_raw_actions", "_has_previous")
close = torch.testing.assert_close


class Robot:
    num_joints = J

    def __init__(self):
        x = torch.arange(N * J).reshape(N, J).float() / 1000
        self.data = SimpleNamespace(**{
            k: SimpleNamespace(torch=v) for k, v in dict(
                joint_pos=x.clone(), default_joint_pos=x + .01,
                joint_vel=3*x, default_joint_vel=x + .05,
                joint_pos_limits=torch.stack((x - .9, x + .9), -1),
                joint_vel_limits=5.0 + 40*x,
                # Non-binding effort limits for the isolated history/rate checks.
                joint_stiffness=torch.full_like(x, 80.),
                joint_damping=torch.full_like(x, 4.5),
                joint_vel_target=torch.zeros_like(x),
                joint_effort_limits=torch.full_like(x, 1000.),
            ).items()
        })

    def find_joints(self, names, preserve_order=False):
        ids = [3, 1, 5] if preserve_order else list(range(J))
        return ids, [f"joint_{j}" for j in ids]

    def set_joint_position_target_index(self, target, joint_ids):
        self.sent = target.clone()


def check(subset):
    robot = Robot()
    d = robot.data
    env = SimpleNamespace(scene={"robot": robot}, num_envs=N, step_dt=.02, device="cpu")
    cfg = LimitedJointPositionActionCfg(asset_name="robot", scale=.25, preserve_order=subset,
                                        joint_names=["joint_3", "joint_1", "joint_5"] if subset else [".*"])
    module, name = cfg.class_type.split(":")
    assert getattr(import_module(module), name) is LimitedJointPositionAction
    bad = cfg.copy()
    bad.torque_fraction = 1.2
    try:
        LimitedJointPositionAction(bad, env)
    except ValueError as exc:
        assert "torque_fraction" in str(exc)
    else:
        raise AssertionError("Missed invalid runtime override")

    term = LimitedJointPositionAction(cfg, env)
    ix = [3, 1, 5] if subset else slice(None)
    assert term._control_dt == .02
    assert term._has_previous.shape == (N, 1) and term._has_previous.dtype == torch.bool
    assert not term._has_previous.any()
    start = d.joint_pos.torch[:, ix].clone()
    close(term.processed_actions, start)
    assert len({getattr(term, k).data_ptr() for k in BUFFERS}) == len(BUFFERS)
    first = torch.full_like(start, .12)
    velocity = (d.joint_vel.torch - d.default_joint_vel.torch)[:, ix]
    term.process_actions(first)
    d.joint_vel.torch.add_(.1)
    close(term._previous_velocity, velocity)
    close(term._previous_intent, start)
    assert term._has_previous.all()
    intent = d.default_joint_pos.torch[:, ix] + first * .25
    close(term._intent, intent)
    close(term.raw_actions, first)
    saved = {k: getattr(term, k).clone() for k in BUFFERS}
    for _ in range(4):
        term.apply_actions()
        close(robot.sent, intent)
        close(term._velocity_rel(), velocity + .1)
    for k in BUFFERS:
        close(getattr(term, k), saved[k])

    term.process_actions(-first)
    close(term._previous_intent, intent)
    close(term._previous_velocity, velocity + .1)
    close(term._previous_target, d.default_joint_pos.torch[:, ix] - first*.25)
    close(term.processed_actions, term._previous_target)
    saved = {k: getattr(term, k).clone() for k in BUFFERS}
    ids = torch.tensor([3, 1])
    d.joint_pos.torch[3] = 2.
    d.joint_pos.torch[1] = -2.
    term.reset(ids)
    for k in BUFFERS:
        close(getattr(term, k)[[0, 2]], saved[k][[0, 2]])
    limits = d.joint_pos_limits.torch[:, ix]
    expected = torch.stack([limits[3, :, 1], limits[1, :, 0]])
    for k in ("_intent", "_previous_intent", "_previous_target", "_processed_actions"):
        close(getattr(term, k)[ids], expected)
    for k in ("_raw_actions", "_previous_velocity", "_has_previous"):
        assert not getattr(term, k)[ids].any()
    term.process_actions(first)
    close(term._previous_intent[ids], expected)
    close(term._previous_intent[[0, 2]], saved["_intent"][[0, 2]])
    term.reset()
    assert not term._has_previous.any() and not term.raw_actions.any()
    close(term.processed_actions, d.joint_pos.torch[:, ix].clamp(*limits.unbind(-1)))
    print(f"{term.action_dim} joints: history, repeated apply, partial and full reset OK")


def check_limits(subset, dt, fraction):
    robot = Robot()
    d = robot.data
    ix = [3, 1, 5] if subset else slice(None)
    env = SimpleNamespace(scene={"robot": robot}, num_envs=N, step_dt=dt, device="cpu")
    cfg = LimitedJointPositionActionCfg(
        asset_name="robot", scale=.25, preserve_order=subset,
        joint_names=["joint_3", "joint_1", "joint_5"] if subset else [".*"],
        target_velocity_fraction=fraction,
    )
    term = LimitedJointPositionAction(cfg, env)
    lo, hi = d.joint_pos_limits.torch[:, ix].unbind(-1)
    step = d.joint_vel_limits.torch[:, ix] * dt * fraction
    offset = d.default_joint_pos.torch[:, ix]
    prev = d.joint_pos.torch[:, ix].clone()
    old_intent = prev.clone()
    sign = torch.tensor([[1.], [-1.], [1.], [-1.]])
    # Drive to both stops, reverse, then reset only two rows during motion.
    steps = int(2.0 / step.min().item()) + 2
    for i in range(2*steps + 2):
        if i == 2*steps:
            ids = torch.tensor([3, 0])
            d.joint_pos.torch[ids] = .2
            term.reset(ids)
            prev[ids] = .2
            old_intent[ids] = .2
        action = torch.ones_like(prev) * sign * (20. if i < steps else -20.)
        # Independent oracle: intersect the two feasible intervals.
        expected = torch.clamp(offset + .25*action,
                               min=torch.maximum(lo, prev-step),
                               max=torch.minimum(hi, prev+step))
        term.process_actions(action)
        close(term.raw_actions, action)
        close(term._previous_intent, old_intent)
        close(term._intent, expected)
        close(term._previous_target, expected)
        close(term.processed_actions, expected)
        term.apply_actions()
        close(robot.sent, expected)
        assert ((robot.sent >= lo) & (robot.sent <= hi)).all()
        assert ((robot.sent-prev).abs() <= step + 1e-6).all()
        if i in (steps-1, 2*steps-1):
            close(robot.sent, torch.where(action > 0, hi, lo))
        prev, old_intent = expected.clone(), expected.clone()

    # Emulate a previous torque projection: sent target differs from intent and pose.
    term._previous_target.copy_(offset)
    term._intent.copy_(offset + .4)
    d.joint_pos.torch.fill_(-.3)
    term.process_actions(torch.full_like(offset, 10.))
    close(term._previous_intent, offset + .4)
    close(term._intent, offset + step)
    print(f"{term.action_dim} joints: hard limits and target rate OK (dt={dt}, fraction={fraction})")


def check_torque(subset, fraction):
    robot = Robot()
    d = robot.data
    ix = [3, 1, 5] if subset else slice(None)
    env = SimpleNamespace(scene={"robot": robot}, num_envs=N, step_dt=.02, device="cpu")
    cfg = LimitedJointPositionActionCfg(
        asset_name="robot", scale=.25, preserve_order=subset, torque_fraction=fraction,
        joint_names=["joint_3", "joint_1", "joint_5"] if subset else [".*"],
    )
    term = LimitedJointPositionAction(cfg, env)
    assert term._torque_conflict.dtype == torch.bool
    assert term._torque_conflict.shape == term.raw_actions.shape
    assert not term._torque_conflict.any()
    # Each row has a different state. Force both signs of infeasible requests,
    # feasible saturation, varying gains, and a damping-only joint.
    x = torch.arange(N*J).reshape(N, J).float()
    d.joint_stiffness.torch.copy_(60 + x % 25)
    d.joint_damping.torch.copy_(1 + x % 4)
    d.joint_effort_limits.torch.copy_(2 + x % 3)
    d.joint_vel_target.torch.copy_(.2 + .01*(x % 6))
    d.joint_stiffness.torch[0, 3] = 0.
    d.joint_stiffness.torch[2, 3] = 0.
    d.joint_vel.torch.copy_(d.joint_vel_target.torch + torch.tensor([[.1], [-.1], [40.], [-40.]]))
    offset = d.default_joint_pos.torch[:, ix]
    step = d.joint_vel_limits.torch[:, ix] * cfg.target_velocity_fraction * env.step_dt
    lo, hi = d.joint_pos_limits.torch[:, ix].unbind(-1)
    prev = d.joint_pos.torch[:, ix].clone()
    old = prev.clone()
    for i in range(4):
        if i == 1:
            assert term._torque_conflict[2:].all() and not term._torque_conflict[:2].any()
            ids = torch.tensor([2, 0])
            d.joint_pos.torch[ids] = .1
            term.reset(ids)
            assert not term._torque_conflict[ids].any() and term._torque_conflict[3].all()
            prev[ids] = .1
            old[ids] = .1
            d.joint_vel.torch.copy_(d.joint_vel_target.torch + .15)
            d.joint_stiffness.torch.mul_(1.2)
        action = torch.ones_like(prev) * torch.tensor([[1.], [-1.], [1.], [-1.]]) * (4 if i%2 == 0 else -4)
        a, b = torch.maximum(lo, prev-step), torch.minimum(hi, prev+step)
        intent = torch.clamp(offset + cfg.scale*action, min=a, max=b)
        kp = d.joint_stiffness.torch[:, ix]
        q = d.joint_pos.torch[:, ix]
        drag = d.joint_damping.torch[:, ix]*(d.joint_vel_target.torch-d.joint_vel.torch)[:, ix]
        cap = fraction*d.joint_effort_limits.torch[:, ix]
        # Oracle in torque space, independent of the position-interval implementation.
        tau_a, tau_b = kp*(a-q)+drag, kp*(b-q)+drag
        conflict = (tau_a > cap) | (tau_b < -cap)
        expected_tau = (kp*(intent-q)+drag).clamp(-cap, cap).clamp(tau_a, tau_b)
        term.process_actions(action)
        term.apply_actions()
        close(term._torque_conflict, conflict)
        close(term.raw_actions, action)
        close(term._previous_intent, old)
        close(term._intent, intent)
        close(term._previous_target, robot.sent)
        assert torch.isfinite(robot.sent).all()
        assert ((robot.sent >= a-1e-6) & (robot.sent <= b+1e-6)).all()
        close(kp*(robot.sent-q)+drag, expected_tau, atol=2e-5, rtol=1e-5)
        close(robot.sent[kp == 0], intent[kp == 0])
        if i == 0:
            assert ((robot.sent[:2]-intent[:2]).abs() > 1e-3).any()
        old, prev = intent.clone(), robot.sent.clone()
    term.reset()
    assert not term._torque_conflict.any()
    print(f"{term.action_dim} joints: torque projection, conflicts and reset OK (fraction={fraction})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limits", action="store_true")
    parser.add_argument("--torque", action="store_true")
    args = parser.parse_args()
    for subset in (False, True):
        check(subset)
        if args.limits or args.torque:
            check_limits(subset, .02, .98)
            check_limits(subset, .01, .5)
        if args.torque:
            check_torque(subset, .98)
            check_torque(subset, .6)
