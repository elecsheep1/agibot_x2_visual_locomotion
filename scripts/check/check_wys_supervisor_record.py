"""CPU test of X2 FPM recording. Real observation functions, synthetic robot and sensors."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

from check_wys_supervisor_lifecycle import (
    FPM, WIDTHS, WYS_TASK, ObservationManager, load_cfg_from_registry, load_source, torch,
)
from isaaclab.managers import ObservationTermCfg
from wys_foot_pred.labels import detect_resets, foothold_labels


class Scene(dict):
    pass


class Manager:
    """Exercise the installed compute loop with policy and critic hooks standing in for scans."""
    compute = ObservationManager.compute
    reset = ObservationManager.reset

    def __init__(self, env, cfg, sup):
        self._env, self.sup = env, sup
        self._obs_buffer = None
        self._group_obs_term_names = {"policy": [], "critic": []}
        self._group_obs_term_cfgs = {}
        self._group_obs_concatenate = {}
        self._group_obs_concatenate_dim = {}
        self._group_obs_term_history_buffer = {}
        self._group_obs_class_instances = []
        self._group_obs_class_term_cfgs = {}
        for name in WIDTHS:
            group = getattr(cfg.observations, name)
            terms = {k: v for k, v in vars(group).items() if isinstance(v, ObservationTermCfg)}
            for term in terms.values():
                assert not term.history_length
                for key in ("sensor_cfg", "asset_cfg"):
                    if key in term.params:
                        term.params[key].body_ids = [1, 0]
            self._group_obs_term_names[name] = list(terms)
            self._group_obs_term_cfgs[name] = list(terms.values())
            self._group_obs_concatenate[name] = group.concatenate_terms
            self._group_obs_concatenate_dim[name] = -1
            self._group_obs_class_term_cfgs[name] = []
            self._group_obs_term_history_buffer[name] = {}

    def compute_group(self, group_name, update_history=False):
        if group_name not in WIDTHS:
            self.sup.pre_step(self._env)
            return torch.zeros(self._env.num_envs, 1)
        return ObservationManager.compute_group(self, group_name, update_history)


def set_frame(env, t):
    # Environment 0 teleports between t=3 and 4. Environment 1 continues walking.
    root = torch.zeros(2, 7)
    root[:, 6] = 1.
    root[:, 0] = torch.tensor([10. if t >= 4 else 0., -3.]) + .05*t
    root[:, 2] = .7
    feet = root[:, None, :].repeat(1, 2, 1)
    feet[:, :, 1] = torch.tensor([-.1, .1])
    feet[:, :, 2] = 0.
    forces = torch.zeros(2, 3, 2, 3)
    forces[:, 1, :, 2] = 2. * contacts(t).flip(1)
    data = env.scene["robot"].data
    data.root_link_pose_w = NS(torch=root)
    data.body_link_pose_w = NS(torch=feet)
    data.root_lin_vel_b = NS(torch=torch.tensor([[t, 0., 0.], [100+t, 0., 0.]]))
    env.scene.sensors["contact_forces"].data.net_forces_w_history = NS(torch=forces)
    env.episode_length_buf = torch.tensor([t % 4, t])
    env._sim_step_counter = t * 4


def contacts(t):
    return torch.tensor([[t % 2, 1 - t % 2], [1 - t % 2, t % 2]], dtype=torch.float32)


def check(module, directory, strict):
    cfg = load_cfg_from_registry(WYS_TASK, "env_cfg_entry_point")
    data = NS()
    for name in ("root_ang_vel_b", "projected_gravity_b", "joint_pos", "default_joint_pos",
                 "joint_vel", "default_joint_vel"):
        setattr(data, name, NS(torch=torch.zeros(2, 31 if "joint" in name else 3)))
    scene = Scene(robot=NS(data=data))
    scene.sensors = {"contact_forces": NS(data=NS())}
    env = NS(cfg=NS(log_dir=directory), device="cpu", num_envs=2, scene=scene,
             command_manager=NS(get_command=lambda name: torch.zeros(2, 3)))
    sup = module.FootPredictionSupervisor(env, num_steps_per_iter=2, bootstrap_iters=1,
                                          refit_iters=6, num_samples=16)
    mgr = env.observation_manager = Manager(env, cfg, sup)
    for t in range(9):
        set_frame(env, t)
        old = mgr._obs_buffer
        if t == 4:
            mgr.reset(env_ids=torch.tensor([0]))
            assert mgr._obs_buffer is old and old["system_state"][0, 0] == 3
        mgr.compute(update_history=True)
        mgr.compute()  # second complete read of the same control step
        assert sup.step_count == t+1
        if t >= 2:
            for name, width in WIDTHS.items():
                buf = sup.buffers[name]
                assert len(buf) == t-1
                assert buf[-1].shape == (2, width) and buf[-1].device.type == "cpu"
                old[name].fill_(-999)  # recorded data must remain independent
    hist = {k: torch.stack(v, 1) for k, v in sup.buffers.items()}
    state, contact, pose = (hist[k] for k in ("system_state", "system_contact", "system_pose"))
    stamps = torch.arange(1., 8.)
    torch.testing.assert_close(state[:, :, 0], torch.stack([stamps, stamps+100]))
    torch.testing.assert_close(contact, torch.stack([contacts(t) for t in range(1, 8)], 1))
    torch.testing.assert_close(pose[:, :, 0], torch.stack([.05*stamps+10*(stamps>=4), .05*stamps-3]))
    assert detect_resets(pose[..., :7]).nonzero().tolist() == [[0, 2]]
    assert hist["system_reset"].squeeze(-1).nonzero().tolist() == [[0, 3]]
    print("Frames 2..8 -> 1..7, 4 groups aligned, duplicate reads, independent CPU copies OK")
    print("Shapes:", {k: tuple(v.shape) for k, v in hist.items()})
    x = state[:, :-1]
    y = foothold_labels(contact, pose, episode_starts=hist["system_reset"].squeeze(-1))
    assert x.shape == (2, 6, 74) and y.shape == (2, 6, 4)
    # Frame 1 state -> frame 2 base. Left lands at 3, right falls back at pre-reset 3.
    torch.testing.assert_close(y[0, 0], torch.tensor([.05, .1, .05, -.1]), atol=2e-6, rtol=0)
    torch.testing.assert_close(y[1, 0], torch.tensor([.1, .1, .05, -.1]), atol=2e-6, rtol=0)
    assert y[..., [0, 2]].abs().max() < .11
    crossing = (pose[:, 1:, 0] - pose[:, :-1, 0]).abs() > .5
    assert crossing.nonzero().tolist() == [[0, 2]] and x[0, 2, 0] == 3.
    torch.testing.assert_close(y[0, 2], torch.tensor([.05, .1, .1, -.1]), atol=2e-6, rtol=0)
    assert torch.equal(crossing, hist["system_reset"][:, 1:, 0].bool())
    print("t+1 labels and cross-episode exclusion mask OK")

    prior = mgr._obs_buffer
    set_frame(env, 9)
    current = {k: mgr.compute_group(k) for k in WIDTHS}
    for missing in (None, *WIDTHS):
        mgr._obs_buffer = None if missing is None else {k: prior[k] for k in WIDTHS if k != missing}
        sup.buffers = {k: [] for k in WIDTHS}
        sup._record(env)
        stale = [k for k in WIDTHS if not torch.equal(sup.buffers[k][0], current[k])]
        if strict or missing is None:
            assert not stale, f"Missing {missing}, recorded old rows for {stale}"
        else:
            for k in stale:
                assert torch.equal(sup.buffers[k][0], prior[k])
            if stale:
                print(f"WARNING: missing {missing}, previous frame used for {stale}")
    print("Cache tests complete", "(strict)" if strict else "(diagnostic)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--supervisor", type=Path, default=FPM / "supervisor.py")
    parser.add_argument("--strict", action="store_true", help="Require all-current fallback for incomplete cache")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp, torch.inference_mode():
        check(load_source(args.supervisor), tmp, args.strict)
