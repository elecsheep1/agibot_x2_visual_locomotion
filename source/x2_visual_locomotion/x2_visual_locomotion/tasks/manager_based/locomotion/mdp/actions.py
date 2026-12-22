import torch

from isaaclab.envs import mdp
from isaaclab.managers import SceneEntityCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction

from .actions_cfg import LimitedJointPositionActionCfg


class LimitedJointPositionAction(JointPositionAction):
    """Joint position action with per-environment control history."""

    def __init__(self, cfg: LimitedJointPositionActionCfg, env):
        cfg.check_limits()

        super().__init__(cfg, env)

        # -- Reuse resolved action joint indices
        self._asset_cfg = SceneEntityCfg(
            name=cfg.asset_name,
            joint_ids=self._joint_ids,
        )

        # -- Policy control timestep
        self._control_dt = env.step_dt

        # -- Current and previous action intent
        self._intent = torch.zeros_like(
            self._processed_actions
        )

        self._previous_intent = torch.zeros_like(
            self._intent
        )

        # -- Previous commanded joint position
        self._previous_target = torch.zeros_like(
            self._intent
        )

        # -- Previous relative joint velocity
        self._previous_velocity = torch.zeros_like(
            self._intent
        )

        # -- Whether a valid previous control frame exists
        self._has_previous = torch.zeros_like(
            self._intent[:, :1],
            dtype=torch.bool,
        )

        # -- Torque projection conflict mask
        self._torque_conflict = torch.zeros_like(
            self._intent,
            dtype=torch.bool,
        )

        self.monitor = None

        # -- Initialize all history buffers
        self.reset()

    def _velocity_rel(self):
        """Return current relative joint velocities."""

        return mdp.joint_vel_rel(
            self._env,
            asset_cfg=self._asset_cfg,
        )

    @property
    def policy_velocity(self):
        """Average adjacent control samples, using only current velocity after reset."""
        current = self._velocity_rel()
        if not self.cfg.average_joint_velocity:
            return current
        return torch.where(self._has_previous, (current + self._previous_velocity) * 0.5, current)

    @property
    def policy_action(self):
        """Normalize the intent before torque projection, optionally averaging two frames."""
        intent = self._intent
        if self.cfg.average_last_action:
            intent = (intent + self._previous_intent) * 0.5
        return (intent - self._offset) / self._scale

    def _project_torque_limits(
        self,
        previous,
        max_delta,
        lower,
        upper,
    ):
        """Project intent onto the feasible PD target interval."""

        # -- Articulation data
        data = self._asset.data
        ids = self._joint_ids

        # -- Current actuator PD gains
        kp = data.joint_stiffness.torch[:, ids]
        kd = data.joint_damping.torch[:, ids]

        # -- Current joint state
        q = data.joint_pos.torch[:, ids]
        dq = data.joint_vel.torch[:, ids]

        # -- Joint velocity target
        dq_target = data.joint_vel_target.torch[:, ids]

        # -- Allowed PD torque magnitude
        cap = (
            self.cfg.torque_fraction
            * data.joint_effort_limits.torch[:, ids]
        )

        # -- Damping contribution
        bias = kd * (dq - dq_target)

        # -- Avoid division by zero
        active = kp > 0

        denom = torch.where(
            active,
            kp,
            1.0,
        )

        # -- Position interval allowed by PD torque
        low = q + (bias - cap) / denom
        high = q + (bias + cap) / denom

        # -- Position and target velocity constraints
        hard_low = torch.maximum(
            lower,
            previous - max_delta,
        )

        hard_high = torch.minimum(
            upper,
            previous + max_delta,
        )

        # -- Intersection of feasible intervals
        left = torch.maximum(
            low,
            hard_low,
        )

        right = torch.minimum(
            high,
            hard_high,
        )

        feasible = left <= right

        # -- Closest legal target for conflicting constraints
        closest = torch.where(
            low > hard_high,
            hard_high,
            hard_low,
        )

        # -- Project action intent
        projected = torch.where(
            feasible,
            self._intent.clamp(
                min=left,
                max=right,
            ),
            closest,
        )

        # -- Update commanded joint position
        self._previous_target.copy_(
            torch.where(
                active,
                projected,
                self._intent,
            )
        )

        # -- Record infeasible torque constraints
        self._torque_conflict.copy_(
            torch.where(
                active,
                ~feasible,
                bias.abs() > cap,
            )
        )

    def process_actions(self, actions):
        """Process one policy action and advance control history."""

        # -- Raw action and affine transformation
        super().process_actions(actions)

        # -- Save history before advancing the simulation
        self._previous_velocity.copy_(
            self._velocity_rel()
        )

        self._previous_intent.copy_(
            self._intent
        )

        self._has_previous.fill_(True)

        # -- Joint position limits
        data = self._asset.data
        ids = self._joint_ids

        limits = data.joint_pos_limits.torch[:, ids]

        lower, upper = limits.unbind(dim=-1)

        # -- Clamp requested joint positions
        desired = self._processed_actions.clamp(
            min=lower,
            max=upper,
        )

        # -- Previous legal commanded target
        previous = self._previous_target.clamp(
            min=lower,
            max=upper,
        )

        # -- Maximum target displacement per control step
        max_delta = (
            data.joint_vel_limits.torch[:, ids]
            * self.cfg.target_velocity_fraction
            * self._control_dt
        )

        # -- Limit target position changes
        delta = (desired - previous).clamp(
            min=-max_delta,
            max=max_delta,
        )

        # -- Position- and velocity-limited action intent
        self._intent.copy_(
            (previous + delta).clamp(
                min=lower,
                max=upper,
            )
        )

        # -- Dynamic PD torque projection
        self._project_torque_limits(
            previous,
            max_delta,
            lower,
            upper,
        )

        # -- Final target consumed by apply_actions()
        self._processed_actions.copy_(
            self._previous_target
        )

        if self.monitor is not None:
            self.monitor.control(self, desired, previous, max_delta, lower, upper)

    def apply_actions(self):
        super().apply_actions()
        if self.monitor is not None:
            self.monitor.substep(self)

    # The parent recreates processed_actions inside the inference-mode rollout.
    @torch.inference_mode()
    def reset(self, env_ids=None):
        """Reset control history for selected environments."""

        ids = slice(None) if env_ids is None else env_ids

        super().reset(ids)

        # -- Joint state after environment reset
        data = self._asset.data

        q = data.joint_pos.torch[:, self._joint_ids]

        limits = data.joint_pos_limits.torch[
            :, self._joint_ids
        ]

        # -- Initialize from the current legal joint position
        lower, upper = limits[ids].unbind(dim=-1)

        target = q[ids].clamp(
            min=lower,
            max=upper,
        )

        # -- Reset action history
        self._intent[ids] = target

        self._previous_intent[ids] = target

        self._previous_target[ids] = target

        self._processed_actions[ids] = target

        # -- Invalidate velocity history
        self._previous_velocity[ids] = 0.0

        self._has_previous[ids] = False

        # -- Reset torque projection conflicts
        self._torque_conflict[ids] = False
        if self.monitor is not None:
            self.monitor.reset(ids)
