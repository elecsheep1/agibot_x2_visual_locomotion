"""Noise models for Watch Your Step observations."""

import torch

from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import NoiseCfg


def wys_uniform_spike_noise(
    data: torch.Tensor,
    cfg,
) -> torch.Tensor:
    """Apply uniform noise and independent random spikes."""

    # -- Uniform noise
    result = (
        data
        + torch.rand_like(data) * (cfg.n_max - cfg.n_min)
        + cfg.n_min
    )

    # -- Spike occurrence
    mask = torch.rand_like(data) < cfg.spike_probability

    # -- Random spike direction
    signs = (
        (torch.rand_like(data) < 0.5).float() * 2.0 - 1.0
    )

    # -- Add spikes
    return result + mask * signs * cfg.spike_amplitude


@configclass
class WYSUniformSpikeNoiseCfg(NoiseCfg):
    """Uniform noise with independent random spikes."""

    func = wys_uniform_spike_noise

    # -- Uniform noise
    n_min: float = -1.0
    n_max: float = 1.0

    # -- Spike noise
    spike_probability: float = 0.0001
    spike_amplitude: float = 1.0