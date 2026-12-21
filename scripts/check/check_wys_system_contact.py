"""Check the WYS contact group against synthetic force histories on CPU."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from isaaclab.managers import ObservationTermCfg
from isaaclab.utils.string import resolve_matching_names
from isaaclab_tasks.utils import load_cfg_from_registry

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import WYS_TASK
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp import observations


def main():
    cfg = load_cfg_from_registry(WYS_TASK, "env_cfg_entry_point")
    cfg.validate()
    groups = cfg.observations
    assert hasattr(groups, "system_contact"), "Register system_contact in X2WatchYourStepObservationsCfg"
    assert hasattr(groups, "system_state")
    group = groups.system_contact
    assert not group.enable_corruption and group.concatenate_terms and not group.history_length
    assert [k for k, v in vars(group).items() if isinstance(v, ObservationTermCfg)] == ["feet_contact"]
    term = group.feet_contact
    assert term.func is observations.body_contact
    assert term.noise is None and term.clip is None and term.scale is None
    assert not term.history_length and not term.modifiers
    assert term.params["threshold"] == 1.0
    ref = term.params["sensor_cfg"]
    assert ref.name == "contact_forces" and ref.preserve_order
    # Put the right foot first, with an unrelated link between the two feet.
    names = ["pelvis", "right_ankle_roll_link", "left_ankle_pitch_link", "left_ankle_roll_link"]
    forces = torch.zeros(6, 3, len(names), 3)
    forces[:, :, [0, 2], :] = 100.0
    forces[0, 0, 3, 2] = 1.01
    forces[1, 2, 1, 0] = -2.0
    forces[2, 0, 1, 1] = 1.5
    forces[2, 1, 3, :2] = 0.8
    forces[3, :, 1, 2] = 1.0
    forces[3, :, 3, 2] = -1.0
    forces[4, 0, 1, 0] = 0.8
    forces[4, 1, 1, 1] = 0.8
    expected = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [0., 0.], [0., 0.], [0., 0.]])
    sensor = NS(num_sensors=len(names), body_names=names,
                find_sensors=lambda keys, preserve_order: resolve_matching_names(keys, names, preserve_order=preserve_order),
                data=NS(net_forces_w_history=NS(torch=forces)))
    sensors = {ref.name: sensor}
    ref.resolve(sensors)
    assert list(ref.body_ids) == [3, 1], ref.body_ids
    print("Left/right contact mapping OK")
    original = forces.clone()
    for n, threshold in [(6, 1.), (1, 1.), (6, 2.)]:
        sensor.data.net_forces_w_history.torch = forces[:n]
        env = NS(scene=NS(sensors=sensors), num_envs=n)
        result = term.func(env, sensor_cfg=ref, threshold=threshold)
        target = expected[:n] if threshold == 1. else torch.zeros_like(expected)
        torch.testing.assert_close(result, target, rtol=0, atol=0)
        assert torch.equal(forces, original)
    print("WYS system_contact [N, 2] OK: strict threshold, history, force norm and float32")


if __name__ == "__main__":
    main()
