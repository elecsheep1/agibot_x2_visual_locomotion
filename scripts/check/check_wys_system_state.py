"""CPU-only WYS system_state contract. No simulator or training required."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from tensordict import TensorDict
from isaaclab_tasks.utils import load_cfg_from_registry
from isaaclab.managers import ObservationTermCfg

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import WYS_TASK
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.observations import proprioceptive_state
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_symmetry import wys_symmetry_augmentation


def check_batch(term, n):
    # Distinct values in every column and row catch ordering and broadcasting errors.
    expected = torch.arange(n * 74, dtype=torch.float32).view(n, 74) - 37
    lin, ang, gravity, cmd, pos, vel = expected.clone().split([3, 3, 3, 3, 31, 31], dim=1)
    q0 = torch.full_like(pos, 7.)
    v0 = torch.full_like(vel, -3.)
    data = NS(root_lin_vel_b=NS(torch=lin), root_ang_vel_b=NS(torch=ang),
              projected_gravity_b=NS(torch=gravity), joint_pos=NS(torch=pos + q0),
              default_joint_pos=NS(torch=q0), joint_vel=NS(torch=vel + v0),
              default_joint_vel=NS(torch=v0))

    def get_command(name):
        assert name == "base_velocity"
        return cmd

    env = NS(scene={"robot": NS(data=data)}, command_manager=NS(get_command=get_command), num_envs=n)
    for _ in range(2):
        state = term.func(env, **term.params)
        torch.testing.assert_close(state, expected, rtol=0, atol=0)
    obs = TensorDict({"system_state": state}, batch_size=[n])
    aug, actions = wys_symmetry_augmentation(NS(unwrapped=env), obs)
    assert actions is None
    torch.testing.assert_close(aug["system_state"], expected.repeat(2, 1), rtol=0, atol=0)
    print(f"system_state [{n}, 74] order, relative joints and augmentation OK")


def main():
    cfg = load_cfg_from_registry(WYS_TASK, "env_cfg_entry_point")
    cfg.validate()
    groups = cfg.observations
    assert hasattr(groups, "system_state"), "Register system_state in X2WatchYourStepObservationsCfg"
    assert not hasattr(groups, "fpm"), "Remove the old fpm registration"
    group = groups.system_state
    assert group.concatenate_terms and not group.enable_corruption
    terms = [k for k, v in vars(group).items() if isinstance(v, ObservationTermCfg)]
    assert terms == ["proprioception"], terms
    term = group.proprioception
    assert term.func is proprioceptive_state
    assert term.noise is None and term.scale is None and term.clip is None
    assert not term.modifiers and not term.history_length and not group.history_length
    agent = load_cfg_from_registry(WYS_TASK, "rsl_rl_cfg_entry_point")
    assert agent.obs_groups == {"actor": ["policy"], "critic": ["critic"]}
    for n in (1, 4, 31):
        check_batch(term, n)
    print("WYS system_state registration and PPO routing OK")


if __name__ == "__main__":
    main()
