"""Measure nominal X2 link masses or check registered WYS startup mass scaling."""
import csv
from pathlib import Path

import gymnasium as gym
import torch
from check_wys_rewards import WYS_TASK, launch_simulation, mdp, run


def measure(cfg, args, baseline=False):
    assert args.task == WYS_TASK
    if baseline:
        cfg.events.add_base_mass = None
    else:
        term = cfg.events.add_base_mass
        assert term is not None and term.mode == "startup" and term.func is mdp.randomize_rigid_body_mass
        p = term.params
        assert p["asset_cfg"].name == "robot" and p["asset_cfg"].body_names == ".*"
        assert p["mass_distribution_params"] == (.8, 1.2) and p["operation"] == "scale"
        assert p.get("distribution", "uniform") == "uniform" and p.get("recompute_inertia", True)
    cfg.scene.num_envs = 20
    with launch_simulation(cfg, args), torch.inference_mode():
        import warp as wp
        from isaaclab.utils.math import quat_apply
        raw = gym.make(args.task, cfg=cfg)
        try:
            env = raw.unwrapped
            robot = env.scene["robot"]
            view = robot.root_view

            def read():
                return wp.to_torch(view.get_masses()).clone(), wp.to_torch(view.get_inertias()).clone()

            mass, inertia = read()
            assert mass.shape == (20, 32) and (mass > 0).all() and torch.isfinite(mass).all()
            assert torch.isfinite(inertia).all()
            if baseline:
                nominal = mass.clone()
            else:
                event = env.event_manager.get_term_cfg("add_base_mass").func
                nominal = event.default_mass
                scale = mass / nominal
                assert (scale >= .8-1e-6).all() and (scale <= 1.2+1e-6).all()
                assert (scale.std(0) > 0).all() and (scale.std(1) > 0).all()
                torch.testing.assert_close(inertia, event.default_inertia * scale[..., None], atol=1e-7, rtol=1e-4)
                print("Link scales and inertia OK", scale.min().item(), scale.max().item())
            torch.testing.assert_close(nominal, nominal[:1].expand_as(nominal))
            total = mass.sum(1)
            print("Total kg nominal, min, mean, max", nominal[0].sum().item(), total.min().item(),
                  total.mean().item(), total.max().item())
            env.reset()
            for partial in (False, True):
                if partial:
                    env.episode_length_buf[::2] = env.max_episode_length - 1
                _, reward, done, timeout, _ = env.step(mass.new_zeros(20, 31))
                assert torch.isfinite(reward).all() and not done.any()
                torch.testing.assert_close(timeout, (torch.arange(20) % 2 == 0) & partial)
                torch.testing.assert_close(read(), (mass, inertia))
                torch.testing.assert_close(robot.data.body_mass.torch, mass)
                idx = robot.body_names.index("torso_link")
                world = quat_apply(robot.data.body_link_pose_w.torch[:, idx, 3:],
                                   robot.permanent_wrench_composer.out_force_b.torch[:, idx])
                level = env.curriculum_manager._curriculum_state["terrain_levels"]
                alpha = max(0., min(.5, .5-float(level)/8))
                target = torch.zeros_like(world)
                target[:, 2] = alpha * total * abs(env.sim.cfg.gravity[2])
                assert alpha > 0
                torch.testing.assert_close(world, target, atol=1e-4, rtol=1e-5)
                print("Gravity OK", alpha, world[:,2].min().item(), world[:,2].max().item())
            path = Path("logs/wys_mass") / ("nominal.csv" if baseline else "randomized.csv")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="") as out:
                writer = csv.writer(out)
                writer.writerow(["body", "nominal_kg", "share_pct"] + [f"env_{i}_kg" for i in range(20)])
                for j, name in enumerate(robot.body_names):
                    kg = nominal[0,j].item()
                    writer.writerow([name, kg, 100*kg/nominal[0].sum().item(), *mass[:,j].tolist()])
            print("Mass, full/partial resets and torso force OK", path)
        finally:
            raw.close()


def check(cfg, agent, args):
    measure(cfg, args)


if __name__ == "__main__":
    run(check, training=True)
