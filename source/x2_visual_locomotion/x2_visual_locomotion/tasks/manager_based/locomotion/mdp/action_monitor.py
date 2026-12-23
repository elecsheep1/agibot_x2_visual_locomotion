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
        self.lateral = term.cfg.track_lateral
        if self.lateral:
            self.age = torch.zeros(len(x), device=x.device, dtype=torch.long)
            self.last_xy = x.new_zeros(len(x), 2)
            self.settle = round(.5 / env.step_dt)
        self.ankles = [i for i, name in enumerate(term._joint_names) if "ankle" in name]
        if self.frequency:
            if self.ankles:
                self.angles = x.new_zeros(10, len(x), len(self.ankles))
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
        if self.lateral:
            self.age[ids] = 0

    def add(self, key, value):
        if key in self.sums:
            self.sums[key].add_(value)
        else:
            self.sums[key] = value.clone()

    def lateral_sample(self, term):
        # Sample the current velocity before applying the next control action.
        cmd = term._env.command_manager.get_command("base_velocity")
        vx, vy, yaw = cmd.unbind(-1)
        stable = (cmd[:, :2] == self.last_xy).all(-1)
        self.age.add_(1).masked_fill_(~stable, 0)
        self.last_xy.copy_(cmd[:, :2])
        valid = ((self.age >= self.settle) & (vx.abs() <= .15) & (yaw.abs() <= .3)
                 & (vy.abs() >= .15) & (vy.abs() <= .35))
        actual = term._asset.data.root_lin_vel_b.torch[:, 1]
        signed = actual * vy.sign()
        self.add("lateral_count", valid.sum())
        self.add("lateral_speed", (signed * valid).sum())
        self.add("lateral_error", ((actual - vy).abs() * valid).sum())
        self.add("lateral_moving", ((signed > .1) & valid).sum())

    def control(self, term, desired, previous, max_delta, lower, upper):
        self.steps += 1
        self.substeps = 0
        if self.lateral:
            self.lateral_sample(term)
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
        if self.ankles:
            self.angles[i].copy_(term._asset.data.joint_pos.torch[:, term._joint_ids][:, self.ankles])
            pp = (self.angles[::2] - self.angles[1::2]).mean(0).abs()
            self.add("ankle_pp", (pp.mean(-1) * valid).sum())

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
            if self.ankles:
                self.add("ankle_sat", (ratio[:, self.ankles] >= 1).float().mean())
            self.add("over98", (ratio > .98001).float().mean())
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
            if self.ankles:
                metrics["Action/ankle_pos_25hz_pp_rad"] = s["ankle_pp"] / s["windows"].clamp_min(1)
        if self.lateral:
            count = s["lateral_count"]
            metrics["Lateral/samples"] = count.float()
            for key, label in (("speed", "signed_vy_mps"), ("error", "mae_mps"), ("moving", "moving_rate")):
                metrics["Lateral/" + label] = s["lateral_" + key] / count.clamp_min(1)
        if self.torque:
            if self.ankles:
                metrics["Torque/ankle_saturation_rate"] = s["ankle_sat"] / self.samples
            metrics["Torque/over_98_rate"] = s["over98"] / self.samples
            metrics["Torque/peak_ratio"] = self.peak.max()
            metrics["Torque/saturation_rate"] = s["saturation"]/self.samples
            for name, ids in self.groups.items():
                if ids:
                    metrics[f"Torque/{name}_peak_ratio"] = self.peak[ids].max()
            self.peak.zero_()
        writer = getattr(self.logger, "writer", None)
        if writer is not None:
            values = dict(zip(metrics, torch.stack(list(metrics.values())).tolist()))
            for name, value in values.items():
                if name.startswith("Lateral/") and name != "Lateral/samples" and not values["Lateral/samples"]:
                    continue
                writer.add_scalar(name, value, self.iteration)
        self.iteration += 1
        self.steps = self.samples = 0
        s.clear()
