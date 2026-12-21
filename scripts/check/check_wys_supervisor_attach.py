"""6.9.2: CPU train/resume/play entry points with real scans and a synthetic scene."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from tensordict import TensorDict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/rsl_rl"))
import train
import play
from runtime import version, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import load_cfg_from_registry
from wys_runner import attach_wys_supervisor, prepare_wys_resume
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_observations import wys_foothold_scan
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_symmetry import _GROUP_TERMS
from x2_visual_locomotion.tasks.manager_based.locomotion.wys_foot_pred.state import get_wys_foothold_state


class SyntheticEnv:
    num_actions = 31
    device = "cpu"
    max_episode_length = 1000

    def __init__(self, cfg):
        self.unwrapped = self
        self.cfg = cfg
        self.num_envs = n = cfg.scene.num_envs
        self._sim_step_counter = 0
        self.episode_length_buf = torch.zeros(n, dtype=torch.long)
        pose = torch.zeros(n, 7)
        pose[:, 2], pose[:, 6] = .7, 1.
        self.scene = {
            "robot": NS(data=NS(root_link_pose_w=NS(torch=pose))),
            "height_scanner": NS(cfg=cfg.scene.height_scanner, data=NS(
                pos_w=NS(torch=pose[:, :3]), quat_w=NS(torch=pose[:, 3:]),
                ray_hits_w=NS(torch=torch.zeros(n, 693, 3)))),
        }
        # Isaac Lab probes dimensions before assigning observation_manager.
        self.baseline = self.scan(True)
        assert self.baseline.shape == (n, 102) and not hasattr(self, "_wys_supervisor")
        dims = [3, 3, 3, 3, 31, 31, 31]
        self.observation_manager = NS(
            active_terms=_GROUP_TERMS,
            group_obs_term_dim={key: [(d,) for d in dims + tail + [102]]
                                for key, tail in (("policy", []), ("critic", [693]))},
        )

    def scan(self, actor):
        return wys_foothold_scan(self, include_z=actor, alignment="full")

    def get_observations(self):
        actor, critic = self.scan(True), self.scan(False)
        torch.testing.assert_close(actor, self.baseline)
        torch.testing.assert_close(critic, self.baseline)
        n = self.num_envs
        return TensorDict({"policy": torch.cat([torch.zeros(n, 105), actor], -1),
                           "critic": torch.cat([torch.zeros(n, 798), critic], -1)}, batch_size=[n])

    def step(self, actions):
        self._sim_step_counter += 4
        obs = self.get_observations()
        self.scan(True)
        target = self.cfg.wys_resume_steps + (self._sim_step_counter // 4 if self.cfg.wys_fpm_train else 0)
        assert self._wys_supervisor.step_count == target
        return obs, -actions.square().mean(-1), torch.zeros(self.num_envs, dtype=torch.long), {}

    def close(self):
        pass


def execute(tmp, checkpoint=None, training=True):
    cfg = load_cfg_from_registry(train.WYS_TASK, "env_cfg_entry_point")
    agent = load_cfg_from_registry(train.WYS_TASK, "rsl_rl_cfg_entry_point")
    agent = handle_deprecated_rsl_rl_cfg(agent, version("rsl-rl-lib"))
    cfg.scene.num_envs = 64 if training else 1
    cfg.sim.device = agent.device = "cpu"
    prepare_wys_resume(cfg, agent, checkpoint, training=training)
    args = NS(task=train.WYS_TASK, checkpoint=checkpoint, max_iterations=1, steps=3)
    module = train if training else play
    instances = []

    def make(task, cfg):
        env = SyntheticEnv(cfg)
        instances.append(env)
        return NS(unwrapped=env, close=env.close)

    def wrap(wrapper, clip_actions):
        base = wrapper.unwrapped
        sup = base._wys_supervisor
        assert sup.train == training and sup.num_steps_per_iter == agent.num_steps_per_env
        assert attach_wys_supervisor(wrapper, agent.num_steps_per_env) is sup
        assert attach_wys_supervisor(base, agent.num_steps_per_env) is sup
        assert "_wys_supervisor" not in vars(wrapper)
        state = get_wys_foothold_state(wrapper)
        base.get_observations()
        assert sup.step_count == cfg.wys_resume_steps
        assert state is get_wys_foothold_state(base)
        return base

    with patch.object(train, "ROOT", tmp), patch.object(module.gym, "make", make), \
         patch.object(module, "launch_simulation", return_value=nullcontext()), \
         patch.object(module, "RslRlVecEnvWrapper", wrap):
        (train.train if training else play.play)(cfg, agent, args)
    assert len(instances) == 1
    return instances[0]


def main(tmp):
    a = execute(tmp)
    path = Path(a.cfg.log_dir) / "model_0.pt"
    expected = {"step_count": 24, "rollout": 24, "model": None}
    assert torch.load(path, weights_only=True, map_location="cpu")["infos"]["wys"] == expected
    b = execute(tmp, path)
    saved = torch.load(Path(b.cfg.log_dir) / "model_1.pt", weights_only=True, map_location="cpu")
    assert saved["infos"]["wys"]["step_count"] == 48
    assert a._wys_supervisor is not b._wys_supervisor and a._wys_supervisor.step_count == 24
    assert {int(v["step"]) for v in saved["optimizer_state_dict"]["state"].values()} == {40}
    c = execute(tmp, path, training=False)
    assert not c._wys_supervisor.train and c._wys_supervisor.step_count == 24
    assert c._wys_supervisor.buffers is None
    print("WYS attach OK: probe/reset=0, train=24, resume=48, play frozen=24, 40 PPO optimizer steps")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(42)
    with TemporaryDirectory() as directory:
        main(Path(directory))
