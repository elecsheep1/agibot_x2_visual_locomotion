"""Read X2 material properties from the PhysX backend after startup and reset."""
import gymnasium as gym
import torch
from check_wys_rewards import WYS_TASK, launch_simulation, mdp, run


def check(cfg, agent, args):
    assert args.task == WYS_TASK
    term = cfg.events.physics_material
    assert term.mode == "startup" and term.func is mdp.randomize_rigid_body_material
    params = term.params
    assert params["asset_cfg"].name == "robot" and params["asset_cfg"].body_names == ".*"
    assert params["num_buckets"] == 64 and params["make_consistent"] is True
    ranges = [(0.3, 1.6), (0.3, 1.2), (0., .5)]
    for key, limits in zip(("static_friction_range", "dynamic_friction_range", "restitution_range"), ranges):
        assert params[key] == limits
    cfg.scene.num_envs = 20
    with launch_simulation(cfg, args), torch.inference_mode():
        import warp as wp
        raw = gym.make(args.task, cfg=cfg)
        try:
            env = raw.unwrapped
            view = env.scene["robot"].root_view

            def read():
                return wp.to_torch(view.get_material_properties()).clone()

            initial = read()
            assert initial.shape == (20, view.max_shapes, 3)
            assert torch.isfinite(initial).all()
            assert (initial[..., 1] <= initial[..., 0]).all()
            for col, (lo, hi) in zip(initial.unbind(-1), ranges):
                assert col.min() >= lo and col.max() <= hi and col.min() < col.max()
            count = initial.reshape(-1, 3).unique(dim=0).shape[0]
            assert 1 < count <= 64
            env.reset()
            torch.testing.assert_close(read(), initial)
            env.episode_length_buf[::2] = env.max_episode_length - 1
            _, _, _, timeout, _ = env.step(initial.new_zeros(20, 31))
            assert timeout[::2].all() and not timeout[1::2].any()
            torch.testing.assert_close(read(), initial)
            print("PhysX startup materials, full and partial reset OK", initial.shape, count)
        finally:
            raw.close()


if __name__ == "__main__":
    run(check, training=True)
