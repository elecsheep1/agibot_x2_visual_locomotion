"""CPU test for current-frame FPM input inside Isaac Lab observation computation."""

import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import torch
from isaaclab.managers import ObservationGroupCfg, ObservationManager, ObservationTermCfg
from isaaclab_tasks.utils import load_cfg_from_registry

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import WYS_TASK
from x2_visual_locomotion.tasks.manager_based.locomotion.wys_foot_pred.inference import get_wys_system_state


def probe(env):
    # Manager construction probes term shapes before assignment to env.
    if not hasattr(env, "observation_manager"):
        return torch.zeros(env.num_envs, 74)
    manager = env.observation_manager
    previous = manager._obs_buffer
    state = get_wys_system_state(NS(unwrapped=env))
    assert manager._obs_buffer is previous
    env.seen.append(previous)
    return state


def check(group, n, probe_first):
    values = torch.arange(n * 74, dtype=torch.float32).reshape(n, 74)
    lin, ang, gravity, cmd, pos, vel = values.split([3, 3, 3, 3, 31, 31], dim=1)
    data = NS(root_lin_vel_b=NS(torch=lin), root_ang_vel_b=NS(torch=ang),
              projected_gravity_b=NS(torch=gravity), joint_pos=NS(torch=pos),
              default_joint_pos=NS(torch=torch.full_like(pos, 3)),
              joint_vel=NS(torch=vel), default_joint_vel=NS(torch=torch.full_like(vel, -2)))
    env = NS(num_envs=n, device="cpu", scene={"robot": NS(data=data)}, seen=[],
             command_manager=NS(get_command=lambda name: cmd), sim=NS(is_playing=lambda: True))
    test_group = ObservationGroupCfg(concatenate_terms=True, enable_corruption=False)
    test_group.read_state = ObservationTermCfg(func=probe)
    groups = {"probe": test_group, "system_state": group}
    if not probe_first:
        groups = dict(reversed(list(groups.items())))
    env.observation_manager = ObservationManager(groups, env)
    prev = None
    for step in range(3):
        if step == 1:
            values.add_(100)
        if step == 2:
            values[0].fill_(-4)  # Simulate a reset of just env 0.
        expected = values.clone()
        expected[:, 12:43] -= 3
        expected[:, 43:] += 2
        result = env.observation_manager.compute(update_history=True)
        assert env.seen[-1] is prev
        for key in ("probe", "system_state"):
            torch.testing.assert_close(result[key], expected, rtol=0, atol=0)
        if prev is not None:
            assert not torch.equal(prev["system_state"][0], expected[0])
        prev = result
    print(f"Current state OK: batch={n}, probe_first={probe_first}")


def main():
    cfg = load_cfg_from_registry(WYS_TASK, "env_cfg_entry_point")
    for n in (1, 64):
        for first in (True, False):
            check(cfg.observations.system_state, n, first)
    for bad, error in (({}, TypeError), (torch.zeros(2, 73), ValueError), (torch.zeros(1, 74), ValueError)):
        compute = Mock(return_value=bad)
        env = NS(num_envs=2, observation_manager=NS(compute_group=compute))
        try:
            get_wys_system_state(env)
        except error:
            pass
        else:
            raise AssertionError("Invalid system_state accepted")
        compute.assert_called_once_with("system_state", update_history=False)
    print("WYS current system_state OK: fresh frame, partial reset, history flag, invalid inputs")


if __name__ == "__main__":
    main()
