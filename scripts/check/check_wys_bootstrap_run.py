"""Audit a fresh WYS Bootstrap run from train.py using its saved config, TensorBoard and checkpoints."""
import argparse
import math
from pathlib import Path

import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


class ConfigLoader(yaml.SafeLoader):
    pass


for tag in ("tuple", "object/apply:builtins.slice"):
    ConfigLoader.add_constructor("tag:yaml.org,2002:python/" + tag, ConfigLoader.construct_sequence)


def audit(path, iterations):
    assert iterations >= 2
    agent = yaml.safe_load((path / "params/agent.yaml").read_text())
    env = yaml.load((path / "params/env.yaml").read_text(), Loader=ConfigLoader)
    assert not agent["resume"] and agent["max_iterations"] == iterations
    assert agent["num_steps_per_env"] == 24 and agent["check_for_nan"]
    assert agent["obs_groups"] == {"actor": ["policy"], "critic": ["critic"]}
    algo = agent["algorithm"]
    assert (algo["num_learning_epochs"], algo["num_mini_batches"]) == (5, 4)
    sym = algo["symmetry_cfg"]
    assert sym["use_data_augmentation"] and not sym["use_mirror_loss"]
    assert sym["data_augmentation_func"].endswith(":wys_symmetry_augmentation")
    expected = {
        "startup": "physics_material add_base_mass base_com default_joint_pos_offset actuator_pd_gains joint_friction",
        "reset": "reset_base reset_robot_joints constant_disturbance wys_drift wys_prediction_cache",
        "interval": "push_robot gravity_assist",
    }
    events = env["events"]
    assert {k: v["mode"] for k, v in events.items() if v} == {
        name: mode for mode, names in expected.items() for name in names.split()
    }
    push = events["push_robot"]
    assert push["func"].endswith(":push_by_setting_velocity")
    assert push["interval_range_s"] == [4., 4.] and not push["is_global_time"]
    assert push["params"]["velocity_range"] == {
        k: [-v, v] for k, v in zip("x y z roll pitch yaw".split(), [.5, .5, .2, .52, .52, .78])
    }
    print("13 events OK, transitions", env["scene"]["num_envs"] * 24 * iterations)
    tb = EventAccumulator(str(path), size_guidance={"scalars": 0}).Reload()
    tags = tb.Tags()["scalars"]
    for tag in tags:
        assert all(math.isfinite(s.value) for s in tb.Scalars(tag)), tag
    for prefix, count in [("Episode_Reward/", 14), ("Episode_Termination/", 3)]:
        assert sum(tag.startswith(prefix) for tag in tags) == count
    for tag in ["Loss/value", "Loss/surrogate", "Loss/entropy", "Loss/symmetry", "Loss/learning_rate",
                "Curriculum/gravity_offset_level", "Curriculum/terrain_levels", "Episode_Termination/nan_state"]:
        series = tb.Scalars(tag)
        assert [s.step for s in series] == list(range(iterations)), tag
        print(tag, series[0].value, "->", series[-1].value)
    assert all(s.value == 0 for s in tb.Scalars("Episode_Termination/nan_state"))
    previous = {}
    for i in (0, iterations - 1):
        ckpt = torch.load(path / f"model_{i}.pt", weights_only=True, map_location="cpu")
        assert ckpt["iter"] == i
        state = ckpt["optimizer_state_dict"]["state"]
        assert {float(v["step"]) for v in state.values()} == {(i + 1) * 20}
        for v in state.values():
            assert all(torch.isfinite(t).all() for t in v.values() if torch.is_tensor(t))
        for model, dim in (("actor", 207), ("critic", 900)):
            weights = ckpt[model + "_state_dict"]
            assert all(torch.isfinite(t).all() for t in weights.values())
            w = weights["mlp.0.weight"]
            assert w.shape == (512, dim)
            if i:
                delta = (w - previous[model]).abs().max().item()
                assert delta > 0
                print(model, "max weight change", delta)
            previous[model] = w
    print("WYS Bootstrap run OK", iterations, "iterations,", iterations * 20, "optimizer steps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--iterations", type=int, required=True)
    args = parser.parse_args()
    audit(args.path, args.iterations)
