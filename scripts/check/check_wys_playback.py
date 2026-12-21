"""Audit real play.py, including the exact FPM association and frozen counter."""
import sys
from pathlib import Path
from unittest.mock import patch
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rsl_rl"))
import play
from runtime import run, ROOT, WYS_PLAY_TASK

def check(cfg, agent, args):
    assert args.task == WYS_PLAY_TASK and cfg.wys_resume_model
    assert not cfg.wys_fpm_train and not cfg.observations.policy.enable_corruption
    assert cfg.episode_length_s == 40. and cfg.events.gravity_assist is None
    assert cfg.events.wys_drift.params["limit"] == 0.
    frames = []
    step = play.RslRlVecEnvWrapper.step
    def capture(env, actions):
        result = step(env, actions)
        obs, _, dones, _ = result
        base = env.unwrapped
        sup = base._wys_supervisor
        assert not sup.train and sup.step_count == cfg.wys_resume_steps and sup.buffers is None
        cache = base._wys_foothold_state
        assert Path(cache.loaded_path).resolve() == Path(cfg.wys_resume_model).resolve()
        assert cache.prediction_step == base._sim_step_counter
        xy = cache.predicted_xy
        torch.testing.assert_close(xy, cache.model(obs["system_state"]))
        for key in ("policy", "critic"):
            torch.testing.assert_close(obs[key][:, -102:][:, [0, 1, 51, 52]], xy.clamp(-1, 1))
        frames.append([v.detach().cpu().clone() for v in (xy, obs["system_contact"], obs["system_pose"], dones)])
        if len(frames) == args.steps:
            assert not base._wys_drift.any()
            target = ROOT / "logs/wys_playback" / args.checkpoint.parent.name / (args.checkpoint.stem + "_frames.pt")
            target.parent.mkdir(exist_ok=True, parents=True)
            torch.save(dict(zip(("xy","contact","pose","done"), [torch.stack(v,1) for v in zip(*frames)])), target)
            print("PLAY PASS", cfg.wys_resume_steps, cfg.wys_resume_model, target)
        return result
    with patch.object(play.RslRlVecEnvWrapper, "step", capture):
        play.play(cfg, agent, args)


if __name__ == "__main__":
    run(check, training=False)
