"""CPU acceptance of the WYS train entry point across a process restart.

Only the simulator and vec-env adapter are replaced. Fixed synthetic motion does
not depend on the actions. The FPM hook is explicit here until step 6.9.
"""
import argparse
from contextlib import nullcontext
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
from tensordict import TensorDict
from check_wys_fpm_trainer import walk

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/rsl_rl"))
import train
from x2_visual_locomotion.tasks.manager_based.locomotion.wys_foot_pred.supervisor import FootPredictionSupervisor
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_symmetry import _GROUP_TERMS

N = 8
KEYS = ("system_state", "system_contact", "system_pose")


class SyntheticEnv:
    device = "cpu"
    num_envs = N
    num_actions = 31
    max_episode_length = 1000

    def __init__(self, cfg, resumed):
        assert cfg.wys_fpm_train and cfg.wys_resume_steps == (168 if resumed else 0)
        self.unwrapped = self
        self.cfg = cfg
        self.scene = {"height_scanner": NS(cfg=cfg.scene.height_scanner)}
        self._sim_step_counter = 0
        self.frames = walk(N, 44 if resumed else 43)[0]
        self.episode_length_buf = torch.zeros(N, dtype=torch.long)
        dims = [3, 3, 3, 3, 31, 31, 31]
        self.observation_manager = NS(
            active_terms=_GROUP_TERMS,
            group_obs_term_dim={key: [(v,) for v in dims + extra + [102]]
                                for key, extra in (("policy", []), ("critic", [693]))},
            _obs_buffer=None,
        )
        self.fits = []

    def get_observations(self):
        sup = self._wys_supervisor
        previous = sup.model_path
        sup.pre_step(self)
        sup.pre_step(self)
        if previous != sup.model_path:
            assert sup.buffers is None and sup.model_ready
            self.fits.append(sup.step_count)
        frame = self._sim_step_counter // 4
        current = {name: value[:, frame] for name, value in zip(KEYS, self.frames)}
        current["system_reset"] = torch.zeros(N, 1)
        self.observation_manager._obs_buffer = current
        state = current["system_state"]
        policy = torch.cat((state, torch.zeros(N, 133)), dim=1)
        critic = torch.cat((state, torch.zeros(N, 826)), dim=1)
        return TensorDict(dict(policy=policy, critic=critic, **current), batch_size=[N])

    def step(self, actions):
        self._sim_step_counter += 4
        obs = self.get_observations()
        sup = self._wys_supervisor
        count = sup.step_count
        assert sup.use_bootstrap_footholds() == (count < 56)
        if 168 < count < 240 or count in (56, 128, 272):
            assert sup.buffers is None
        if count in (55, 127, 168, 271):
            assert all(len(sup.buffers[k]) == {55: 31, 127: 32, 168: 1, 271: 32}[count] for k in KEYS)
        return obs, -actions.square().mean(-1), torch.zeros(N, dtype=torch.long), {}

    def close(self):
        pass


def worker(root, checkpoint):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    resumed = checkpoint is not None
    envs = []

    def short_schedule(env, num_steps_per_iter):
        assert num_steps_per_iter == 24
        sup = FootPredictionSupervisor(
            env, num_steps_per_iter=num_steps_per_iter, bootstrap_iters=1, refit_iters=3, num_samples=N*32)
        assert sup.warm_started == resumed
        if resumed:
            assert Path(sup.model_path).name == "foot_model_5.pt" and sup._skip_until == 240
        return sup

    def make(task, cfg):
        assert task == train.WYS_TASK
        envs.append(SyntheticEnv(cfg, resumed))
        return envs[-1]

    argv = ["train.py", "--task", train.WYS_TASK, "--num_envs", str(N), "--device", "cpu",
            "--viz", "none", "--max_iterations", "5" if resumed else "7", "physics=physx",
            "agent.save_interval=1"]
    if resumed:
        argv += ["--checkpoint", str(checkpoint)]
    with patch.object(train, "ROOT", root), patch.object(train, "launch_simulation", return_value=nullcontext()), \
         patch.object(train.gym, "make", make), patch.object(train, "RslRlVecEnvWrapper", lambda env, **kw: env), \
         patch("wys_runner.FootPredictionSupervisor", short_schedule), patch.object(sys, "argv", argv):
        train.run(train.train, training=True)
    assert len(envs) == 1
    assert envs[0].fits == ([272] if resumed else [56, 128]), envs[0].fits
    print("Actual supervisor refits", envs[0].fits)


def check(root):
    first = None
    previous = None
    for start, end in ((0, 6), (7, 11)):
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", str(root)]
        if first is not None:
            cmd += ["--checkpoint", str(first)]
        result = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        if result.returncode or "Actual supervisor refits" not in result.stdout:
            raise RuntimeError(result.stdout[-1100:] + result.stderr[-2200:])
        print(next(l for l in result.stdout.splitlines() if "Actual supervisor refits" in l))
        directory = next(root.rglob(f"model_{start}.pt")).parent
        assert sorted(int(f.stem[6:]) for f in directory.glob("model_*.pt")) == list(range(start, end+1))
        for it in range(start, end+1):
            path = directory / f"model_{it}.pt"
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            meta = ckpt["infos"]["wys"]
            assert ckpt["iter"] == it and meta["step_count"] == (it+1)*24
            assert {int(x["step"]) for x in ckpt["optimizer_state_dict"]["state"].values()} == {(it+1)*20}
            weight = ckpt["actor_state_dict"]["mlp.0.weight"]
            assert torch.isfinite(weight).all()
            if previous is not None:
                assert not torch.equal(weight, previous)
            previous = weight
            expected = None if it < 2 else 2 if it < 5 else 5 if it < 11 else 11
            if expected is None:
                assert meta["model"] is None
            else:
                model = (directory / meta["model"]).resolve()
                assert model.name == f"foot_model_{expected}.pt"
                assert model.parent == (first.parent if 7 <= it < 11 else directory)
                pred = torch.jit.load(str(model), map_location="cpu")(torch.zeros(1, 74))
                assert pred.shape == (1, 4) and torch.isfinite(pred).all()
            if it in (0, 2, 5, 6, 7, 11):
                print(path.name, "count", meta["step_count"], "FPM", meta["model"])
        first = directory / "model_6.pt"
    print("WYS timeline OK: 12 PPO iterations, 240 optimizer steps, 3 FPM fits, restart and cross-run references")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.checkpoint)
    else:
        with TemporaryDirectory() as directory:
            check(Path(directory))
