from __future__ import annotations

import math
import os
import re

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from .trainer import fit_foot_predictor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# -- WYS foot prediction model filename
_MODEL_PATTERN = re.compile(
    r"foot_model_(\d+)\.pt"
)

# -- PPO checkpoint filename
_PPO_PATTERN = re.compile(
    r"model_(\d+)\.pt"
)


def latest_foot_model(
    directory: str | Path | None,
    *,
    max_iteration: int | None = None,
) -> str | None:
    """Return the latest WYS foot model within the iteration limit."""

    # -- Validate the model directory
    if not directory or not Path(directory).is_dir():
        return None

    # -- Collect eligible foot prediction models
    found = []

    for path in Path(directory).iterdir():

        # -- Match the complete model filename
        match = _MODEL_PATTERN.fullmatch(path.name)

        if not match or not path.is_file():
            continue

        # -- Extract the model iteration
        iteration = int(match.group(1))

        # -- Exclude models newer than the PPO checkpoint
        if max_iteration is None or iteration <= max_iteration:
            found.append(
                (iteration, str(path))
            )

    # -- Return the latest eligible model
    return max(found)[1] if found else None


def foot_model_for_checkpoint(
    checkpoint: str | Path,
) -> str | None:
    """Find the latest WYS foot model for a PPO checkpoint."""

    # -- Get PPO checkpoint path
    path = Path(checkpoint)

    # -- Validate checkpoint existence
    if not path.is_file():
        raise FileNotFoundError(path)

    # -- Extract PPO iteration from the checkpoint filename
    match = _PPO_PATTERN.fullmatch(path.name)

    if not match:
        raise ValueError(
            f"Expected model_<iteration>.pt, got {path.name}"
        )

    # -- Find the latest eligible foot prediction model
    return latest_foot_model(
        path.parent,
        max_iteration=int(match.group(1)),
    )


class FootPredictionSupervisor:
    def __init__(
        self,
        env: ManagerBasedRLEnv,
        train: bool = True,
        num_steps_per_iter: int = 24,
        bootstrap_iters: int = 500,
        refit_iters: int = 500,
        num_samples: int = 500_000,
        train_kwargs: dict | None = None,
    ):
        # -- Enable FPM fitting only during training
        self.train = train and getattr(
            env.cfg,
            "wys_fpm_train",
            True,
        )
        self.num_steps_per_iter = num_steps_per_iter
        self.bootstrap_steps = bootstrap_iters * num_steps_per_iter
        self.refit_steps = refit_iters * num_steps_per_iter
        self.record_steps = math.ceil(num_samples / env.num_envs)
        self.train_kwargs = train_kwargs or {}
        self.logger = None
        self._last_prediction_step = -1
        self._prediction_stats = []
        self.device = env.device

        # -- Validate the FPM training schedule
        if self.train:
            self._validate_schedule(env.num_envs)

        # -- Current training directory
        self.log_dir = getattr(
            env.cfg,
            "log_dir",
            None,
        ) or os.getcwd()

        # -- Previous training directory
        self.load_run_dir = getattr(
            env.cfg,
            "load_run_dir",
            None,
        )

        # -- PPO checkpoint used for WYS model matching
        checkpoint = getattr(
            env.cfg,
            "wys_ppo_checkpoint",
            None,
        )

        # -- Get restored supervisor progress
        restored = getattr(
            env.cfg,
            "wys_resume_steps",
            0,
        )

        # -- Restore exact FPM association if available
        if restored:
            self.model_path = env.cfg.wys_resume_model

        elif checkpoint is not None:
            self.model_path = foot_model_for_checkpoint(
                checkpoint
            )

        else:
            self.model_path = (
                latest_foot_model(self.log_dir)
                or latest_foot_model(self.load_run_dir)
            )

        # -- Initialize model availability
        self.model_ready = self.model_path is not None

        self.warm_started = self.model_ready

        # -- Restore training progress
        self.step_count = restored

        # -- Avoid counting the initial observation probe again
        self.last_sim_step = 0 if restored else -1

        # -- Start with an empty trajectory buffer
        self.buffers = None

        # -- Skip an interrupted recording window
        self._skip_until = 0

        if self.train and restored > self.bootstrap_steps:

            phase = (
                restored - self.bootstrap_steps
            ) % self.refit_steps

            if phase < self.record_steps:

                self._skip_until = (
                    restored
                    - phase
                    + self.refit_steps
                )
        print(
            f"[FPM] log dir {self.log_dir}, model {self.model_path}, "
            f"bootstrap {self.bootstrap_steps} steps, record {self.record_steps} steps every {self.refit_steps}"
        )

    def _validate_schedule(self, num_envs: int) -> None:
        """Validate the FPM recording and refitting schedule."""

        # -- Validate rollout and bootstrap duration
        if self.num_steps_per_iter <= 0 or self.bootstrap_steps < 0:
            raise ValueError(
                "Expected positive rollout length and nonnegative "
                "bootstrap duration."
            )

        # -- Validate the recording window
        if not 3 <= self.record_steps < self.refit_steps:
            raise ValueError(
                f"Expected 3 <= record_steps < refit_steps, got "
                f"record_steps={self.record_steps}, "
                f"refit_steps={self.refit_steps}."
            )

        # -- First recording skips phase zero
        # -- Label generation removes one additional time step
        first_samples = num_envs * (self.record_steps - 2)

        # -- Get the training fraction used by the FPM trainer
        fraction = self.train_kwargs.get(
            "train_fraction",
            0.8,
        )

        # -- Validate the dataset split ratio
        if not 0 < fraction < 1:
            raise ValueError(
                "train_fraction must be between 0 and 1."
            )

        # -- Validate training and validation dataset sizes
        n_train = int(fraction * first_samples)

        if n_train < 2 or first_samples - n_train < 1:
            raise ValueError(
                f"First FPM fit needs at least 2 training and "
                f"1 validation samples, got "
                f"train={n_train}, "
                f"val={first_samples - n_train}."
            )

    def pre_step(self, env: ManagerBasedRLEnv):
        if not self.train or env._sim_step_counter == self.last_sim_step:
            return
        self.last_sim_step = env._sim_step_counter
        self.step_count += 1

        # -- Skip bootstrap and interrupted recording windows
        if (
            self.step_count <= self.bootstrap_steps
            or self.step_count < self._skip_until
        ):
            return
        phase = (self.step_count - self.bootstrap_steps) % self.refit_steps
        if phase < self.record_steps:
            if self.buffers is None:
                print(f"[FPM] recording at iteration {self.step_count // self.num_steps_per_iter}")
                self.buffers = {name: [] for name in (
                    "system_state", "system_contact", "system_pose", "system_reset"
                )}
            self._record(env)
        elif phase == self.record_steps and self.buffers is not None:
            self._refit()

    def _record(self, env: ManagerBasedRLEnv) -> None:
        """Record synchronized system observations for FPM training."""

        # -- Get the observation manager
        manager = env.observation_manager

        # -- Get the latest completed observation buffer
        cached = getattr(
            manager,
            "_obs_buffer",
            None,
        ) or {}

        # -- Use cached observations only when all groups are available
        if all(name in cached for name in self.buffers):
            frame = cached

        else:
            # -- Recompute all groups to avoid mixing time steps
            frame = {
                name: manager.compute_group(name)
                for name in self.buffers
            }

        # -- Store independent CPU copies
        for name, buf in self.buffers.items():
            buf.append(
                frame[name].clone().cpu()
            )

    def _writer(self):
        return getattr(self.logger, "writer", None)

    def log_prediction(self, xy: torch.Tensor) -> None:
        """Aggregate on device, then transfer only two scalars per PPO rollout."""
        writer = self._writer()
        if writer is None or self.step_count == self._last_prediction_step:
            return
        self._last_prediction_step = self.step_count
        self._prediction_stats.append(torch.stack((xy.reshape(-1, 2).norm(dim=1).mean(), xy.abs().amax())))
        if self.step_count % self.num_steps_per_iter == 0:
            stats = torch.stack(self._prediction_stats)
            self._prediction_stats.clear()
            iteration = self.step_count // self.num_steps_per_iter - 1
            writer.add_scalar("FPM/mean_radius_m", stats[:, 0].mean().item(), iteration)
            writer.add_scalar("FPM/max_abs_xy_m", stats[:, 1].amax().item(), iteration)

    def _refit(self):
        hist = {name: torch.stack(buf, dim=1) for name, buf in self.buffers.items()}
        self.buffers = None
        iteration = self.step_count // self.num_steps_per_iter
        save_path = os.path.join(self.log_dir, f"foot_model_{iteration}.pt")
        print(f"[FPM] refitting on {hist['system_state'].shape[:2]} (envs, steps)")
        starts = hist["system_reset"].squeeze(-1).bool()
        writer = self._writer()
        epochs = self.train_kwargs.get("num_epochs", 25)

        def log_epoch(epoch, train_loss, val_loss):
            index = ((self.step_count - self.bootstrap_steps) // self.refit_steps) * epochs + epoch
            writer.add_scalar("FPM_epoch/train_huber", train_loss, index)
            writer.add_scalar("FPM_epoch/val_huber", val_loss, index)
            if epoch == epochs - 1:
                writer.add_scalar("FPM/train_huber", train_loss, iteration)
                writer.add_scalar("FPM/val_huber", val_loss, iteration)

        excluded = int(starts[:, 1:].sum())
        samples = starts[:, 1:].numel() - excluded
        if writer is not None:
            writer.add_scalar("FPM/excluded_transitions", excluded, iteration)
            writer.add_scalar("FPM/samples", samples, iteration)
        train_size = int(samples * self.train_kwargs.get("train_fraction", 0.8))
        if train_size < 2 or train_size >= samples:
            print(f"[FPM] skipping refit: only {samples} valid pairs")
            return
        fit_foot_predictor(
            hist["system_state"],
            hist["system_contact"].float(),
            hist["system_pose"],
            episode_starts=starts,
            on_epoch=log_epoch if writer is not None else None,
            save_path=save_path,
            device=self.device,
            **self.train_kwargs,
        )
        self.model_path = save_path
        self.model_ready = True

    def use_bootstrap_footholds(self) -> bool:
        if not self.model_ready:
            return True
        if self.warm_started:
            return False
        return self.step_count < self.bootstrap_steps
