"""Test Actor-only filtering and 50 Hz diagnostics with deterministic CPU signals."""
from types import SimpleNamespace as NS
import torch

from check_limited_joint_position_action import (
    LimitedJointPositionAction, LimitedJointPositionActionCfg, Robot, N, close,
)
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.action_monitor import ActionMonitor


def check():
    robot = Robot()
    d = robot.data
    env = NS(scene={"robot": robot}, num_envs=N, step_dt=.02, device="cpu", cfg=NS(decimation=4))
    cfg = LimitedJointPositionActionCfg(asset_name="robot", joint_names=[".*"], scale=.25)
    term = LimitedJointPositionAction(cfg, env)
    values = {}
    def record(key, value, iteration):
        assert iteration == 7
        values[key] = value

    term.monitor = ActionMonitor(term, NS(writer=NS(add_scalar=record)), 24, 7)
    d.joint_effort_limits.torch.fill_(.2)
    x = torch.ones_like(term.raw_actions)
    start = (term._intent-term._offset)/term._scale
    close(term.policy_action, start)
    with torch.inference_mode():
        for k in range(24):
            sign = 1 if k % 2 == 0 else -1
            d.joint_vel.torch.copy_(d.default_joint_vel.torch + sign*x)
            close(term.policy_velocity, x if k == 0 else 0*x)
            old = term._intent.clone()
            term.process_actions(.12*sign*x)
            assert (term._intent-term._previous_target).abs().max() > 1e-4
            expected = ((old+term._intent)*.5-term._offset)/.25
            close(term.policy_action, expected)
            for _ in range(4):
                term.apply_actions()
                close(term.policy_action, expected)
    assert abs(values["Action/joint_vel_25hz_pp"]-2.) < 1e-5
    assert abs(values["Action/raw_25hz_pp"]-.24) < 1e-5
    assert abs(values["Action/valid_window_rate"]-15/24) < 1e-6
    assert values["Torque/peak_ratio"] > 1 and values["Limiter/conflict_rate"] > 0
    d.joint_vel.torch.copy_(d.default_joint_vel.torch + x)
    term.reset(torch.tensor([1, 3]))
    close(term.policy_velocity[1::2], x[1::2])
    close(term.policy_velocity[::2], 0*x[::2])
    close(term.policy_action[1::2], start[1::2])
    close(term.policy_action[::2], expected[::2])
    close(term.monitor.count, torch.tensor([10, 0, 10, 0]))
    cfg.average_joint_velocity = False
    close(term.policy_velocity, x)
    cfg.average_last_action = False
    close(term.policy_action, (term._intent-term._offset)/.25)
    term.reset()
    assert not term.monitor.count.any()
    print("Actor velocity and intent, 25 Hz cancellation, monitoring and partial reset OK")


if __name__ == "__main__":
    check()
