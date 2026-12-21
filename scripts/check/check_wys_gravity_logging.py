"""Verify WYS curriculum order, reset statistics and real TensorBoard scalars."""
import math
import torch
from check_wys_bootstrap import check, run


def verify_logs(env, log_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_events import wys_gravity_offset_level

    name = "gravity_offset_level"
    terms = env.curriculum_manager.active_terms
    assert terms.index("terrain_levels") < terms.index(name), terms
    term = env.cfg.curriculum.gravity_offset_level
    assert term.func is wys_gravity_offset_level
    event = env.event_manager.get_term_cfg("gravity_assist")
    assert term.params == {k: event.params[k] for k in ("init_offset", "cutoff_level")}
    assert term.params == {"init_offset": .5, "cutoff_level": 4.}
    tag = "Curriculum/" + name
    events = EventAccumulator(log_dir).Reload()
    level, = events.Scalars("Curriculum/terrain_levels")
    ratio, = events.Scalars(tag)
    assert level.step == ratio.step
    # This short rollout stays in the linear part of the schedule.
    assert 0 <= level.value <= 4
    assert math.isclose(ratio.value, .5 - level.value / 8, abs_tol=1e-6)
    print("TensorBoard OK", tag, ratio.value, "terrain", level.value, "step", ratio.step)
    with torch.inference_mode():
        _, extras = env.reset()
        for phase in ("full", "partial"):
            if phase == "partial":
                env.episode_length_buf[1::2] = env.max_episode_length - 1
                _, _, _, timeout, extras = env.step(torch.zeros(env.num_envs, 31, device=env.device))
                assert timeout.tolist() == [False, True] * (env.num_envs // 2)
            mean = env.scene.terrain.terrain_levels.float().mean()
            expected = (.5 - mean / 8).clamp(0, .5).reshape(1)
            torch.testing.assert_close(env.curriculum_manager._curriculum_state[name], expected)
            assert math.isclose(extras["log"][tag], expected.item(), abs_tol=1e-6)
            print(phase, "reset gravity logging OK", expected.item())
        state = env.curriculum_manager._curriculum_state
        ids = torch.tensor([1, 3], device=env.device)
        saved = state["terrain_levels"]
        try:
            for level, expected in ((0, .5), (2, .25), (4, 0.), (6, 0.)):
                state["terrain_levels"] = mean.new_tensor(level)
                torch.testing.assert_close(term.func(env, ids, **term.params), mean.new_tensor([expected]))
        finally:
            state["terrain_levels"] = saved
        print("WYS gravity curriculum logging OK")


def verify(cfg, agent, args):
    assert agent.logger == "tensorboard"
    check(cfg, agent, args, verify_logs=verify_logs)


if __name__ == "__main__":
    run(verify, training=True)
