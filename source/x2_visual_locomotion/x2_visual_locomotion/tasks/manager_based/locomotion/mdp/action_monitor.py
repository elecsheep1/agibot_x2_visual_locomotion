"""Control-frequency diagnostics and pre-step PD demand for position actuators."""
import torch


class ActionMonitor:
    """Aggregate on device and write one sample per PPO rollout."""

    def __init__(self, term, logger, rollout, iteration):
        self.logger = logger
        self.rollout = rollout
        self.iteration = iteration
        self.steps = 0
        self.samples = 0
        self.sums = {}
        self.frequency = term.cfg.track_frequency
        self.torque = term.cfg.track_substep_torque
        env = term._env
        self.decimation = 1 if getattr(env, "_physics_handles_decimation", False) else env.cfg.decimation
        x = term.raw_actions
        if self.frequency:
            # Ten control frames at 50 Hz. The odd/even contrast measures 25 Hz.
            self.ring = x.new_zeros((10, 4, *x.shape))
            self.count = torch.zeros(len(x), device=x.device, dtype=torch.long)
            self.cursor = 0
        if self.torque:
            self.peak = x.new_zeros(x.shape[1])
            self.groups = {g: [i for i, name in enumerate(term._joint_names) if g in name]
                           for g in ("ankle", "waist", "wrist")}

    def reset(self, ids):
        if self.frequency:
            self.count[ids] = 0

    def add(self, key, value):
        if key in self.sums:
            self.sums[key].add_(value)
        else:
            self.sums[key] = value.clone()

    def control(self, term, desired, previous, max_delta, lower, upper):
        self.steps += 1
        self.substeps = 0
        request = term.raw_actions * term._scale + term._offset
        sent = term.processed_actions
        self.add("Limiter/position_rate", ((request < lower) | (request > upper)).float().mean())
        self.add("Limiter/velocity_rate", ((desired-previous).abs() > max_delta).float().mean())
        self.add("Limiter/torque_rate", ((sent-term._intent).abs() > 1e-6).float().mean())
        self.add("Limiter/conflict_rate", term._torque_conflict.float().mean())
        self.add("Limiter/target_correction_rad", (request-sent).abs().mean())
        if not self.frequency:
            return
        ring, i = self.ring, self.cursor
        a = sent - ring[i-1, 2]
        b = ring[i-1, 2] - ring[i-2, 2]
        valid = (self.count >= 2)[:, None]
        reversal = (a*b < 0) & (a.abs() > .03) & (b.abs() > .03)
        self.add("Action/reversal_rate", (valid & reversal).sum() / (valid.sum()*sent.shape[1]).clamp_min(1))
        for dest, src in zip(ring[i], (term.raw_actions, term._intent, sent, term._previous_velocity)):
            dest.copy_(src)
        self.cursor = (i+1) % len(ring)
        self.count.add_(1).clamp_max_(len(ring))
        valid = self.count == len(ring)
        pp = (ring[::2]-ring[1::2]).mean(0).abs().mean(-1)
        self.add("pp", (pp * valid).sum(1))
        self.add("windows", valid.sum())

    def substep(self, term):
        self.substeps += 1
        if self.torque:
            # Implicit drives: this is the PD request at the start of each substep,
            # not a measurement of solver impulses or hardware torque.
            data, ids = term._asset.data, term._joint_ids
            tau = (data.joint_stiffness.torch[:, ids] * (term.processed_actions-data.joint_pos.torch[:, ids])
                   + data.joint_damping.torch[:, ids] *
                   (data.joint_vel_target.torch[:, ids]-data.joint_vel.torch[:, ids]))
            ratio = tau.abs() / data.joint_effort_limits.torch[:, ids].clamp_min(1e-6)
            torch.maximum(self.peak, ratio.amax(0), out=self.peak)
            self.add("saturation", (ratio >= 1).float().mean())
            self.samples += 1
        if self.steps == self.rollout and self.substeps == self.decimation:
            self.flush()

    def flush(self):
        s = self.sums
        metrics = {k: v/self.steps for k, v in s.items() if "/" in k}
        if self.frequency:
            keys = ("raw_25hz_pp", "intent_25hz_pp_rad", "sent_25hz_pp_rad", "joint_vel_25hz_pp")
            metrics.update(zip(("Action/"+k for k in keys), s["pp"]/s["windows"].clamp_min(1)))
            metrics["Action/valid_window_rate"] = s["windows"] / (self.steps * len(self.count))
        if self.torque:
            metrics["Torque/peak_ratio"] = self.peak.max()
            metrics["Torque/saturation_rate"] = s["saturation"]/self.samples
            for name, ids in self.groups.items():
                if ids:
                    metrics[f"Torque/{name}_peak_ratio"] = self.peak[ids].max()
            self.peak.zero_()
        writer = getattr(self.logger, "writer", None)
        if writer is not None:
            for name, value in zip(metrics, torch.stack(list(metrics.values())).tolist()):
                writer.add_scalar(name, value, self.iteration)
        self.iteration += 1
        self.steps = self.samples = 0
        s.clear()
