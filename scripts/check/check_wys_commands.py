"""Exercise the turn-in-place command in a test-only WYS PhysX environment."""
import sys
from pathlib import Path

import gymnasium as gym
import torch
from isaaclab_tasks.utils import launch_simulation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/rsl_rl"))
from runtime import run
from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import WYS_TASK


def verify(env):
    env.reset()
    term = env.command_manager.get_term("base_velocity")
    from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
    assert isinstance(term, UniformVelocityCommand)
    assert type(term).__name__ == "TurnInPlaceVelocityCommand"
    assert type(term).__module__.endswith(".mdp.commands")
    assert term.cfg.rel_turning_envs == .02
    ids = torch.arange(4, device=env.device)
    term.cfg.rel_turning_envs = 1.
    term._resample_command(ids)
    assert term.is_turning_env.all()
    term.cfg.rel_turning_envs = 0.
    term._resample_command(ids[::2])
    assert term.is_turning_env.tolist() == [False, True, False, True]
    # Four cases: walking, turning, standing, standing + turning.
    term.is_standing_env[:] = ids >= 2
    term.is_heading_env[:] = True
    term.heading_target[:] = term.robot.data.heading_w.torch + .8
    term.vel_command_b[:, :2] = term.vel_command_b.new_tensor([.6, -.3])
    term._update_command()
    target = term.command.new_tensor([[.6, -.3, .4], [0., 0., .4], [0., 0., 0.], [0., 0., 0.]])
    torch.testing.assert_close(term.command, target, rtol=0, atol=1e-6)
    term.cfg.rel_turning_envs = .02
    env.reset()
    for _ in range(5):
        obs, *_ = env.step(torch.zeros(4, 31, device=env.device))
        for group in ("policy", "critic", "system_state"):
            torch.testing.assert_close(obs[group][:, 9:12], term.command)
    print("WYS command OK: isolated config, partial resampling, heading, standing overlap, 5 PhysX steps")


def check(cfg, agent, args):
    """Inject only into this test environment before the production registration step."""
    from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.commands import (
        TurnInPlaceVelocityCommandCfg, make_turn_in_place_command,
    )
    assert args.task == WYS_TASK
    cfg.scene.num_envs = 4
    gen = cfg.scene.terrain.terrain_generator
    gen.num_rows, gen.num_cols = 2, 4
    base = cfg.commands.base_velocity
    cmd = TurnInPlaceVelocityCommandCfg()
    assert cmd.class_type == f"{make_turn_in_place_command.__module__}:make_turn_in_place_command"
    assert cmd.rel_turning_envs == 0.
    for key in ("asset_name", "resampling_time_range", "rel_standing_envs", "rel_heading_envs",
                "heading_command", "heading_control_stiffness", "ranges"):
        setattr(cmd, key, getattr(base, key))
    cmd.debug_vis = False
    cmd.rel_turning_envs = .02
    cfg.commands.base_velocity = cmd
    assert "pxr.UsdGeom" not in sys.modules, "USD loaded before SimulationApp"
    with launch_simulation(cfg, args), torch.inference_mode():
        print("USD after launch:", getattr(sys.modules.get("pxr.UsdGeom"), "__file__", None))
        raw = gym.make(args.task, cfg=cfg)
        try:
            verify(raw.unwrapped)
        finally:
            raw.close()


if __name__ == "__main__":
    run(check, training=True)
