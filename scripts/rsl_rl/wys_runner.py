from pathlib import Path
import os

import torch

from rsl_rl.runners import OnPolicyRunner

from x2_visual_locomotion.tasks.manager_based.locomotion.wys_foot_pred.supervisor import (
    FootPredictionSupervisor,
    foot_model_for_checkpoint,
)


def attach_wys_supervisor(env, num_steps_per_iter: int) -> FootPredictionSupervisor:
    """Attach one supervisor after scene creation and before the wrapper resets."""
    base = getattr(env, "unwrapped", env)
    supervisor = getattr(base, "_wys_supervisor", None)
    if supervisor is None:
        supervisor = FootPredictionSupervisor(base, num_steps_per_iter=num_steps_per_iter)
        # Initial observation queries do not advance the PPO rollout.
        supervisor.last_sim_step = base._sim_step_counter
        base._wys_supervisor = supervisor
    return supervisor


def prepare_wys_resume(
    cfg,
    agent,
    checkpoint,
    *,
    training,
):
    """Prepare WYS checkpoint information before environment creation."""

    # -- Initialize runtime settings
    cfg.wys_fpm_train = training
    cfg.wys_ppo_checkpoint = None
    cfg.wys_resume_steps = 0
    cfg.wys_resume_model = None

    # -- Training from scratch
    if checkpoint is None:
        return

    # -- Load checkpoint metadata on CPU
    path = Path(checkpoint).resolve()

    saved = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    cfg.wys_ppo_checkpoint = str(path)

    # -- Read WYS metadata
    meta = (saved.get("infos") or {}).get("wys")

    # -- Legacy checkpoint compatibility
    if meta is None:

        cfg.wys_resume_steps = (
            int(saved["iter"]) + 1
        ) * agent.num_steps_per_env

        cfg.wys_resume_model = foot_model_for_checkpoint(
            path
        )

        return

    # -- Validate rollout length
    if meta["rollout"] != agent.num_steps_per_env:
        raise ValueError(
            "WYS rollout length changed since the checkpoint"
        )

    # -- Restore supervisor counter
    cfg.wys_resume_steps = int(meta["step_count"])

    if cfg.wys_resume_steps <= 0:
        raise ValueError(
            "Invalid WYS step count"
        )

    # -- Restore the exact foot prediction model
    if meta["model"] is not None:

        model = (path.parent / meta["model"]).resolve()

        if not model.is_file():
            raise FileNotFoundError(model)

        cfg.wys_resume_model = str(model)


class WYSOnPolicyRunner(OnPolicyRunner):
    """WYS runner with foot prediction checkpoint metadata."""

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        # RSL-RL initializes its writer inside learn. Share its lifetime and run directory.
        sup = self.env.unwrapped._wys_supervisor
        term = self.env.unwrapped.action_manager.get_term("joint_pos")
        if hasattr(term, "monitor"):
            from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.action_monitor import ActionMonitor

            term.monitor = ActionMonitor(term, self.logger, sup.num_steps_per_iter, self.current_learning_iteration)
        sup.logger = self.logger
        try:
            return super().learn(num_learning_iterations, init_at_random_ep_len)
        finally:
            sup.logger = None
            if hasattr(term, "monitor"):
                term.monitor = None

    def save(self, path, infos=None):

        # -- Get the environment-specific supervisor
        sup = getattr(
            self.env.unwrapped,
            "_wys_supervisor",
            None,
        )

        if sup is not None:

            # -- Preserve existing checkpoint metadata
            infos = dict(infos or {})

            # -- Save WYS training state
            infos["wys"] = {
                "step_count": sup.step_count,

                "rollout": sup.num_steps_per_iter,

                "model": (
                    os.path.relpath(
                        sup.model_path,
                        Path(path).resolve().parent,
                    )
                    if sup.model_path is not None
                    else None
                ),
            }

        # -- Save PPO parameters and optimizer state
        super().save(path, infos)

    def load(
        self,
        path,
        load_cfg=None,
        strict=True,
        map_location=None,
    ):

        # -- Restore the original PPO training state
        infos = super().load(
            path,
            load_cfg,
            strict,
            map_location,
        )

        # Adaptive PPO uses a separate scalar before it writes the next optimizer LR.
        if (load_cfg is None or load_cfg.get("optimizer")) and self.alg.schedule == "adaptive":
            self.alg.learning_rate = self.alg.optimizer.param_groups[0]["lr"]
            print(f"[WYS] Restored adaptive learning rate {self.alg.learning_rate:.9g}")

        # -- Continue from the next PPO iteration
        if load_cfg is None or load_cfg.get("iteration", False):
            self.current_learning_iteration += 1

        return infos
