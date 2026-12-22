import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import (
    ObservationGroupCfg,
    ObservationTermCfg,
    SceneEntityCfg,
)
from isaaclab.utils.configclass import configclass
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import ObservationsCfg


MAX_DEPTH = 5.0

def depth_image(env):
    """Return row-major optical depth normalized by the far plane."""
    image = env.scene["depth_camera"].data.output["distance_to_image_plane"].torch
    return image.flatten(1).nan_to_num(nan=MAX_DEPTH).clamp(0, MAX_DEPTH) / MAX_DEPTH


@configclass
class DepthCfg(ObservationGroupCfg):
    image = ObservationTermCfg(func=depth_image)


def elevation_map(env) -> torch.Tensor:
    """Return terrain heights relative to the robot pelvis."""

    # -- Get sensor and robot
    sensor = env.scene["height_scanner"]            # Isaac Lab 的 scene 管理当前环境中的实体。
    robot = env.scene["robot"]

    # -- Ray hit positions in world frame
    ray_hits_w = sensor.data.ray_hits_w.torch       # 获取射线交点

    # -- Terrain height in world frame
    terrain_height = ray_hits_w[..., 2]

    # -- Pelvis height in world frame
    base_height = robot.data.root_link_pose_w.torch[:, 2:3]     # 使用 2:3 我们需要保留第二个维度，从而利用 PyTorch 的广播机制。

    # -- Relative terrain height
    heights = terrain_height - base_height

    # -- Reshape into 2D elevation map
    pattern = sensor.cfg.pattern_cfg

    nx = round(pattern.size[0] / pattern.resolution) + 1
    ny = round(pattern.size[1] / pattern.resolution) + 1

    if pattern.ordering == "xy":
        height_map = heights.reshape(env.num_envs, ny, nx)

    elif pattern.ordering == "yx":
        height_map = heights.reshape(
            env.num_envs, nx, ny
        ).transpose(1, 2)

    else:
        raise ValueError(
            f"Unsupported grid ordering: {pattern.ordering}"
        )

    return height_map

    return height_map


def elevation_map_flat(env) -> torch.Tensor:
    """Flatten the elevation map for MLP observations."""

    height_map = elevation_map(env)

    return height_map.flatten(start_dim=1)


def proprioceptive_state(env) -> torch.Tensor:
    """Return the unscaled, noise-free X2 proprioceptive state."""

    robot = env.scene["robot"]

    # -- Base linear velocity (3)
    base_lin_vel = robot.data.root_lin_vel_b.torch

    # -- Base angular velocity (3)
    base_ang_vel = robot.data.root_ang_vel_b.torch

    # -- Projected gravity (3)
    projected_gravity = robot.data.projected_gravity_b.torch

    # -- Velocity commands (3)
    velocity_commands = env.command_manager.get_command(
        "base_velocity"
    )

    # -- Relative joint positions (31)
    joint_pos = (
        robot.data.joint_pos.torch
        - robot.data.default_joint_pos.torch
    )

    # -- Relative joint velocities (31)
    joint_vel = (
        robot.data.joint_vel.torch
        - robot.data.default_joint_vel.torch
    )

    # -- Concatenate proprioceptive state (74)
    state = torch.cat(
        (
            base_lin_vel,
            base_ang_vel,
            projected_gravity,
            velocity_commands,
            joint_pos,
            joint_vel,
        ),
        dim=-1,
    )

    return state


def body_contact(
    env,
    threshold: float,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Return binary body contacts from the force history."""

    # -- Get contact sensor
    sensor = env.scene.sensors[sensor_cfg.name]

    # -- Select contact force history
    # Shape: [num_envs, history_length, num_bodies, 3]
    forces = sensor.data.net_forces_w_history.torch[
        :, :, sensor_cfg.body_ids, :
    ]

    # -- Compute contact force magnitude
    # Shape: [num_envs, history_length, num_bodies]
    force_norm = torch.linalg.vector_norm(
        forces,
        dim=-1,
    )

    # -- Maximum contact force over history
    # Shape: [num_envs, num_bodies]
    peak_force = force_norm.amax(dim=1)

    # -- Binary contact state
    return (peak_force > threshold).float()


def body_pos_b(
    env,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Return body positions expressed in the robot base frame."""

    # -- Get robot data
    data = env.scene[asset_cfg.name].data

    # -- Root link pose in the world frame
    # Shape: [num_envs, 7]
    root = data.root_link_pose_w.torch

    # -- Selected body positions in the world frame
    # Shape: [num_envs, num_bodies, 3]
    pos_w = data.body_link_pose_w.torch[
        :, asset_cfg.body_ids, :3
    ]

    # -- Relative positions in the world frame
    # 从世界坐标中的身体位置 pos_w 减去根部位置，得到相对位移 rel_w
    rel_w = pos_w - root[:, None, :3]

    # -- Expand root orientations across selected bodies
    quat = root[:, None, 3:7].expand(
        -1,
        rel_w.shape[1],
        -1,
    )

    # -- Rotate positions into the base frame
    # 用根部姿态四元数的逆旋转，把相对位移从世界坐标系转到机器人根部坐标系。
    pos_b = math_utils.quat_apply_inverse(
        quat,
        rel_w,
    )

    # -- Flatten body positions
    return pos_b.flatten(1)


@configclass
class X2BlindObservationsCfg(ObservationsCfg):
    critic: ObservationsCfg.PolicyCfg = ObservationsCfg.PolicyCfg()


    def __post_init__(self):
        self.policy.base_lin_vel = None
        self.policy.height_scan = None
        self.critic.enable_corruption = False


@configclass
class X2VisualObservationsCfg(X2BlindObservationsCfg):
    depth: DepthCfg = DepthCfg()





def policy_joint_velocity(env):
    """Read the position action's relative joint velocity without advancing history."""
    return env.action_manager.get_term("joint_pos").policy_velocity


def policy_last_action(env):
    """Read the normalized position intent before torque projection."""
    return env.action_manager.get_term("joint_pos").policy_action
