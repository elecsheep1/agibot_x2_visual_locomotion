"""Symmetry utilities for the X2 humanoid robot."""

import torch


# -- Number of actuated joints
_NUM_JOINTS = 31


# -- Proprioceptive state dimensions
_BASE_STATE_DIM = 12
_PROPRIO_DIM = _BASE_STATE_DIM + 2 * _NUM_JOINTS


# -- Left-right joint pairs (left_id, right_id)
_JOINT_PAIRS = (
    # Lower body
    (0, 1),      # Hip pitch
    (3, 4),      # Hip roll
    (6, 7),      # Hip yaw
    (9, 10),     # Knee
    (14, 15),    # Ankle pitch
    (19, 20),    # Ankle roll

    # Upper body
    (12, 13),    # Shoulder pitch
    (17, 18),    # Shoulder roll
    (21, 22),    # Shoulder yaw
    (23, 24),    # Elbow
    (25, 26),    # Wrist yaw
    (27, 28),    # Wrist pitch
    (29, 30),    # Wrist roll
)


# -- Centerline joints
_JOINT_SINGLES = (
    2,     # Waist yaw
    5,     # Waist pitch
    8,     # Waist roll
    11,    # Head yaw
    16,    # Head pitch
)


# -- Initialize identity permutation
_JOINT_PERM = list(range(_NUM_JOINTS))


# -- Build left-right joint permutation
for _left, _right in _JOINT_PAIRS:
    _JOINT_PERM[_left] = _right
    _JOINT_PERM[_right] = _left


# -- Joints requiring sign inversion under sagittal reflection
_JOINT_NEGATIVE_IDS = (
    # Lower body
    3, 4,      # Hip roll
    6, 7,      # Hip yaw
    19, 20,    # Ankle roll

    # Waist
    2,         # Waist yaw
    8,         # Waist roll

    # Head
    11,        # Head yaw

    # Upper body
    17, 18,    # Shoulder roll
    21, 22,    # Shoulder yaw
    25, 26,    # Wrist yaw
    29, 30,    # Wrist roll
)


# -- Initialize joint mirror signs
_JOINT_SIGN = [1.0] * _NUM_JOINTS


# -- Apply sign inversion
for _joint_id in _JOINT_NEGATIVE_IDS:
    _JOINT_SIGN[_joint_id] = -1.0


# -- Mirror signs for base state and velocity commands
_BASE_STATE_SIGN = (
    # Base linear velocity
    1.0, -1.0,  1.0,

    # Base angular velocity
    -1.0,  1.0, -1.0,

    # Projected gravity
    1.0, -1.0,  1.0,

    # Velocity commands
    1.0, -1.0, -1.0,
)


def mirror_joints(x: torch.Tensor) -> torch.Tensor:
    """Mirror X2 joint positions, velocities or actions.

    Args:
        x: Joint data with shape (..., 31).

    Returns:
        Mirrored joint data with the same shape, dtype and device.
    """

    # -- Validate joint dimension
    if x.ndim == 0 or x.shape[-1] != _NUM_JOINTS:
        raise ValueError(
            f"Expected joint data with shape (..., {_NUM_JOINTS}), "
            f"got {tuple(x.shape)}."
        )

    # -- Match input device and dtype
    signs = x.new_tensor(_JOINT_SIGN)

    # -- Permute joints and apply mirror signs
    return x[..., _JOINT_PERM] * signs


def mirror_proprioception(x: torch.Tensor) -> torch.Tensor:
    """Mirror the 74D X2 proprioceptive state.

    Args:
        x: Proprioceptive state with shape (..., 74).

    Returns:
        Mirrored state with the same shape, dtype and device.
    """

    # -- Validate proprioceptive dimension
    if x.ndim == 0 or x.shape[-1] != _PROPRIO_DIM:
        raise ValueError(
            f"Expected proprioceptive data with shape "
            f"(..., {_PROPRIO_DIM}), got {tuple(x.shape)}."
        )

    # -- Split proprioceptive state
    base_state, joint_pos, joint_vel = torch.split(
        x,
        (_BASE_STATE_DIM, _NUM_JOINTS, _NUM_JOINTS),
        dim=-1,
    )

    # -- Mirror base state
    base_signs = x.new_tensor(_BASE_STATE_SIGN)
    mirrored_base = base_state * base_signs

    # -- Mirror relative joint positions
    mirrored_joint_pos = mirror_joints(joint_pos)

    # -- Mirror relative joint velocities
    mirrored_joint_vel = mirror_joints(joint_vel)

    # -- Concatenate mirrored proprioceptive state
    return torch.cat(
        (
            mirrored_base,
            mirrored_joint_pos,
            mirrored_joint_vel,
        ),
        dim=-1,
    )
