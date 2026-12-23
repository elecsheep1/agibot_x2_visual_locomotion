"""Run a short, isolated V1 -> V5 resume on Isaac Lab 3 and read back the results."""
import argparse
import math
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[2]


def verify(checkpoint, run):
    def load(path):
        return torch.load(path, map_location="cpu", weights_only=True)

    initial = load(checkpoint)
    final = load(run / "model_14008.pt")
    assert initial["iter"] == 14000 and final["iter"] == 14008
    meta = final["infos"]["wys"]
    assert meta["step_count"] == 14009 * 24 and meta["rollout"] == 24
    assert (run / meta["model"]).samefile(checkpoint.with_name("foot_model_13505.pt"))
    for key in ("actor_state_dict", "critic_state_dict"):
        weights = final[key]
        assert all(torch.isfinite(w).all() for w in weights.values())
        assert any(not torch.equal(w, initial[key][name]) for name, w in weights.items())
    for idx, state in final["optimizer_state_dict"]["state"].items():
        assert int(state["step"]) - int(initial["optimizer_state_dict"]["state"][idx]["step"]) == 160

    tb = EventAccumulator(str(run)).Reload()
    steps = list(range(14001, 14009))
    for tag in ("Action/ankle_pos_25hz_pp_rad", "Action/joint_vel_25hz_pp", "Torque/over_98_rate",
                "Torque/ankle_saturation_rate", "Torque/saturation_rate", "Limiter/conflict_rate",
                "Lateral/samples", "FPM/mean_radius_m", "Loss/learning_rate"):
        series = tb.Scalars(tag)
        assert [x.step for x in series] == steps and all(math.isfinite(x.value) for x in series), tag
    valid = [x.step for x in tb.Scalars("Lateral/samples") if x.value > 0]
    assert valid, "No qualifying lateral commands in the smoke test"
    for label in ("signed_vy_mps", "mae_mps", "moving_rate"):
        series = tb.Scalars("Lateral/" + label)
        assert [x.step for x in series] == valid and all(math.isfinite(x.value) for x in series)
    print("V5 PASS: 14001-14008, 160 optimizer updates, FPM and TensorBoard OK", run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--verify-only", type=Path, help="Existing smoke-test run directory")
    args = parser.parse_args()
    path = args.checkpoint.resolve(strict=True)
    run = args.verify_only
    if run is None:
        experiment = "x2_wys_v5_check_" + uuid4().hex[:8]
        subprocess.run([sys.executable, "scripts/isaaclab3_migration/run.py", "train",
                        "--task", "X2-WatchYourStep-V5-v0", "--checkpoint", str(path),
                        "--device", args.device, "--viz", "none", "--num_envs", "128",
                        "--max_iterations", "8", "--seed", "42", "agent.logger=tensorboard",
                        "agent.experiment_name=" + experiment], cwd=ROOT, check=True)
        run, = (ROOT / "logs/rsl_rl" / experiment).iterdir()
    verify(path, run)
