"""CPU integration of WYS FPM, real observation terms and both 7x7 patches."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from isaaclab.managers import ObservationGroupCfg, ObservationManager
from isaaclab_tasks.utils import load_cfg_from_registry

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import WYS_TASK
from x2_visual_locomotion.tasks.manager_based.locomotion.wys_foot_pred import supervisor
from x2_visual_locomotion.tasks.manager_based.locomotion.wys_foot_pred.model import NormalizedFootPredictor


def export(path, shift):
    layer = torch.nn.Linear(74, 4)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[:, :4] = torch.eye(4)
        layer.bias.fill_(shift)
    model = NormalizedFootPredictor(layer, torch.zeros(74), torch.ones(74))
    torch.jit.script(model).save(str(path))


def expected(xy, actor):
    # Identity rotations, scanner +0.10 m along X, shared drift (+.05, -.05).
    # Ray hit Z = row-major index / 1000. Patch order is Y-fast.
    rows = []
    for coords in xy.tolist():
        features = []
        for x, y in (coords[:2], coords[2:]):
            features.extend((x, y))
            cx = 16 + round((x - .10 + .05) / .05)
            cy = 10 + round((y - .05) / .05)
            for dx in range(-3, 4):
                for dy in range(-3, 4):
                    col = min(32, max(0, cx + dx))
                    row = min(20, max(0, cy + dy))
                    features.append(.8 - (row * 33 + col) / 1000 - .5 + (.03 if actor else 0))
        rows.append(features)
    return torch.tensor(rows)


def main(root):
    cfg = load_cfg_from_registry(WYS_TASK, "env_cfg_entry_point")
    cfg.log_dir = str(root)
    n = 2
    x = torch.tensor([[.211, .163, -.107, -.144], [.904, .481, -.842, -.522]])
    zeros = NS(torch=torch.zeros(n, 31))
    pose = torch.tensor([[0., 0., .7, 0., 0., 0., 1.]]).repeat(n, 1)
    robot = NS(root_link_pose_w=NS(torch=pose), root_lin_vel_b=NS(torch=x[:, :3]),
               root_ang_vel_b=NS(torch=torch.cat((x[:, 3:], torch.zeros(n, 2)), 1)),
               projected_gravity_b=NS(torch=torch.zeros(n, 3)), joint_pos=zeros,
               default_joint_pos=zeros, joint_vel=zeros, default_joint_vel=zeros)
    hits = torch.zeros(n, 693, 3)
    hits[:, :, 2] = torch.arange(693) / 1000
    sensor = NS(pos_w=NS(torch=torch.tensor([[.1, 0., .8]]).repeat(n, 1)),
                quat_w=NS(torch=pose[:, 3:]), ray_hits_w=NS(torch=hits))
    env = NS(cfg=cfg, num_envs=n, device="cpu", _sim_step_counter=0, sim=NS(is_playing=lambda: True),
             scene={"robot": NS(data=robot), "height_scanner": NS(cfg=cfg.scene.height_scanner, data=sensor)},
             command_manager=NS(get_command=lambda name: torch.zeros(n, 3)),
             _wys_drift=torch.tensor([[.05, -.05, .03]]).repeat(n, 1))
    groups = {}
    for name in ("policy", "critic"):
        group = ObservationGroupCfg(concatenate_terms=True, enable_corruption=False)
        group.foothold_scan = getattr(cfg.observations, name).foothold_scan
        groups[name] = group
    groups["system_state"] = cfg.observations.system_state
    env.observation_manager = ObservationManager(groups, env)
    fixed = torch.tensor([[0., .1, 0., -.1]]).repeat(n, 1)

    def verify(coords):
        result = env.observation_manager.compute()
        for name in ("policy", "critic"):
            assert result[name].shape == (n, 102)
            torch.testing.assert_close(result[name], expected(coords, name == "policy"), atol=1e-6, rtol=0)

    verify(fixed)
    sup = env._wys_supervisor = supervisor.FootPredictionSupervisor(env, bootstrap_iters=1, num_samples=n * 8)
    env._sim_step_counter += 4
    verify(fixed)
    assert sup.step_count == 1

    # Enter the last step before refit. Only replace the expensive optimizer.
    for shift in (0., -.05):
        before = sup.bootstrap_steps + sup.record_steps - 1 + (sup.refit_steps if shift else 0)
        sup.step_count = before
        sup.buffers = {k: [torch.zeros(n, d)] * 7 for k, d in
                       (("system_state", 74), ("system_contact", 2), ("system_pose", 27), ("system_reset", 1))}
        def fit(*args, save_path, **kwargs):
            export(save_path, shift)

        env._sim_step_counter += 4
        with patch.object(supervisor, "fit_foot_predictor", side_effect=fit) as fit_mock:
            verify(x + shift)
            fit_mock.assert_called_once()
        assert sup.step_count == before + 1
        x[0, 0] += .10
        env._sim_step_counter += 4
        verify(x + shift)
        assert sup.step_count == before + 2
    print("WYS FPM scan OK: bootstrap, same-step refit x2, current state, 2x102D, drift, clipping, step count")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with TemporaryDirectory() as directory:
        main(Path(directory))
