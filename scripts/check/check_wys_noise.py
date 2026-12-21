"""Check WYS velocity noise without launching a simulator."""
import sys
from pathlib import Path

import torch
from isaaclab.managers import ObservationTermCfg
from isaaclab.utils.noise import NoiseCfg

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_noise import (
    WYSUniformSpikeNoiseCfg, wys_uniform_spike_noise,
)


def check_actor_config():
    from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_observations import (
        X2WatchYourStepObservationsCfg,
    )

    groups = X2WatchYourStepObservationsCfg()
    assert groups.policy.enable_corruption
    assert not groups.critic.enable_corruption and not groups.system_state.enable_corruption
    for name, bound, amplitude, scale in (("base_lin_vel", .15, 5., 1.), ("base_ang_vel", .2, 10., .2)):
        term = getattr(groups.policy, name)
        cfg = term.noise
        assert isinstance(cfg, WYSUniformSpikeNoiseCfg)
        assert (cfg.n_min, cfg.n_max, cfg.spike_amplitude, cfg.spike_probability) == (
            -bound, bound, amplitude, 1e-4)
        assert term.scale == scale and term.clip is None
        assert getattr(groups.critic, name).noise is None
    print("WYS Actor velocity configuration OK")


def apply_noise(x, cfg):
    term = ObservationTermCfg(func=lambda env: x, noise=cfg)
    assert isinstance(term.noise, NoiseCfg) and term.noise.func is wys_uniform_spike_noise
    before = x.clone()
    y = term.noise.func(x, term.noise)
    assert torch.equal(before, x)
    assert (y.shape, y.dtype, y.device) == (x.shape, x.dtype, x.device)
    assert torch.isfinite(y).all()
    return y


def check_velocity(name, bound, amplitude):
    cfg = WYSUniformSpikeNoiseCfg(n_min=-bound, n_max=bound, spike_probability=1e-4,
                                  spike_amplitude=amplitude)
    x = torch.zeros(1024, 4096, 3)
    y = apply_noise(x, cfg)
    spikes = y.abs() > amplitude / 2
    count = spikes.sum().item()
    expected = x.numel() * cfg.spike_probability
    assert abs(count - expected) < 6 * expected**0.5, count
    positive = (y[spikes] > 0).sum().item()
    assert abs(positive - count / 2) < 3 * count**0.5
    # Detect unintended sharing across axes, neighbouring environments or time.
    for axis in range(3):
        assert (spikes.narrow(axis, 1, spikes.size(axis)-1) &
                spikes.narrow(axis, 0, spikes.size(axis)-1)).sum() < 10
    residual = y - spikes * y.sign() * amplitude
    assert residual.abs().max() <= bound + 1e-6
    bins = torch.histc(residual, bins=20, min=-bound-1e-6, max=bound+1e-6)
    avg = x.numel() / 20
    assert (bins - avg).abs().max() < 6 * avg**0.5
    print(f"{name} OK: spikes={count}/{x.numel()}, signs=+{positive}/-{count-positive}, "
          f"uniform mean={residual.mean():.7f}, std={residual.std():.7f}")


if __name__ == "__main__":
    check_actor_config()
    torch.manual_seed(42)
    x = torch.randn(4096, 3)
    for p in (0.0, 1.0):
        cfg = WYSUniformSpikeNoiseCfg(n_min=0., n_max=0., spike_probability=p, spike_amplitude=5.)
        torch.testing.assert_close((apply_noise(x, cfg) - x).abs(), torch.full_like(x, p * 5))
    print("NoiseCfg, input preservation and p=0/1 OK")
    check_velocity("base_lin_vel", 0.15, 5.)
    check_velocity("base_ang_vel", 0.2, 10.)
