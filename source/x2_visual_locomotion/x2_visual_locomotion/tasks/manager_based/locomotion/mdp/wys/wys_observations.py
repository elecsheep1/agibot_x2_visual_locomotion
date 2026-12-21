import torch

from isaaclab.envs import mdp
from isaaclab.managers import (
    ObservationGroupCfg,
    ObservationTermCfg,
    SceneEntityCfg,
)
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from x2_visual_locomotion.utils.grid_sampling import make_patch_offsets

from ...wys_foot_pred.inference import predict_wys_footholds
from ..observations import (
    body_contact,
    body_pos_b,
    proprioceptive_state,
)
from .wys_events import get_wys_drift
from .wys_noise import WYSUniformSpikeNoiseCfg
from .wys_sampling import (
    wys_footholds_to_map_xy,
    wys_height_scan,
)


def _wys_pose_wxyz(
    pose: torch.Tensor,
) -> torch.Tensor:
    """Convert Isaac Lab XYZW poses to the WYS WXYZ format."""

    return pose[..., [0, 1, 2, 6, 3, 4, 5]]


def wys_base_pose_w(env) -> torch.Tensor:
    """Return the root world pose in the WYS WXYZ format."""

    # -- Root link pose in the world frame
    pose = env.scene["robot"].data.root_link_pose_w.torch

    # -- Convert quaternion convention
    return _wys_pose_wxyz(pose)


def wys_body_pose_w(
    env,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Return selected body world poses in the WYS WXYZ format."""

    # -- Get robot body poses
    pose = env.scene[asset_cfg.name].data.body_link_pose_w.torch

    # -- Select target bodies
    pose = pose[:, asset_cfg.body_ids, :]

    # -- Convert quaternion convention
    pose = _wys_pose_wxyz(pose)

    # -- Flatten body poses
    return pose.flatten(1)


def _wys_feet_cfg() -> SceneEntityCfg:
    """Return the ordered left and right foot links."""

    return SceneEntityCfg(
        "robot",
        body_names=[
            "left_ankle_roll_link",
            "right_ankle_roll_link",
        ],
        preserve_order=True,
    )


def wys_elevation_map(env) -> torch.Tensor:
    """Return the WYS elevation map relative to the height scanner."""

    # -- Height scanner
    sensor = env.scene["height_scanner"]

    # -- Ray hit heights in world frame
    hit_z = sensor.data.ray_hits_w.torch[..., 2]

    # -- Replace invalid ray hits
    hit_z = torch.nan_to_num(
        hit_z,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    # -- Sensor height in world frame
    sensor_z = sensor.data.pos_w.torch[:, 2:3]

    # -- WYS relative terrain heights
    heights = sensor_z - hit_z - 0.5

    # -- Grid dimensions
    pattern = sensor.cfg.pattern_cfg

    nx = round(pattern.size[0] / pattern.resolution) + 1
    ny = round(pattern.size[1] / pattern.resolution) + 1

    # -- Reshape into a 2D elevation map
    if pattern.ordering == "xy":
        height_map = heights.reshape(env.num_envs, ny, nx)

    elif pattern.ordering == "yx":
        height_map = heights.reshape(
            env.num_envs, nx, ny
        ).transpose(1, 2).contiguous()

    else:
        raise ValueError(
            f"Unsupported grid ordering: {pattern.ordering}"
        )

    return height_map


def wys_observation_drift(
    env,
    *,
    include_z: bool,
) -> torch.Tensor:
    """Return the WYS map drift used by an observation group."""

    # -- Get shared per-episode map drift
    drift = get_wys_drift(env)

    # -- Include both planar and vertical drift
    if include_z:
        return drift

    # -- Preserve shared XY drift without modifying the shared buffer
    observation_drift = drift.clone()

    observation_drift[:, 2] = 0.0

    return observation_drift


def wys_bootstrap_footholds(env) -> torch.Tensor:
    """Return fixed WYS bootstrap footholds in the base frame."""

    # -- Get cached bootstrap footholds
    footholds = getattr(
        env,
        "_wys_bootstrap_footholds",
        None,
    )

    # -- Initialize fixed footholds on first access
    if footholds is None:

        footholds = torch.tensor(
            [[0.0, 0.1, 0.0, -0.1]],
            dtype=torch.float32,
            device=env.device,
        )

        footholds = footholds.expand(
            env.num_envs,
            -1,
        )

        env._wys_bootstrap_footholds = footholds

    return footholds


def get_wys_patch_offsets(env) -> torch.Tensor:
    """Return cached WYS 7x7 patch offsets in official ordering."""

    # -- Get cached patch offsets
    offsets = getattr(
        env,
        "_wys_patch_offsets",
        None,
    )

    # -- Initialize offsets on first access
    if offsets is None:

        offsets = make_patch_offsets(
            patch_size=7,
            device=env.device,
            ordering="yx",
        )

        env._wys_patch_offsets = offsets

    return offsets


def wys_foothold_scan(
    env,
    *,
    include_z: bool,
    alignment: str,
) -> torch.Tensor:
    """Build the raw 102D WYS foothold-gated terrain observation."""

    # -- Update the WYS foot prediction supervisor
    supervisor = getattr(
        env,
        "_wys_supervisor",
        None,
    )

    if supervisor is not None:
        supervisor.pre_step(env)

    # -- Get robot and height scanner
    robot = env.scene["robot"]
    sensor = env.scene["height_scanner"]

    # -- Robot root pose in the world frame
    root_pose_w = robot.data.root_link_pose_w.torch

    root_pos_w = root_pose_w[:, :3]
    root_quat_w = root_pose_w[:, 3:7]

    # -- Height scanner pose in the world frame
    sensor_pos_w = sensor.data.pos_w.torch
    sensor_quat_w = sensor.data.quat_w.torch

    # -- Full WYS elevation map
    height_map = wys_elevation_map(env)

    # -- Predict footholds or use fixed bootstrap coordinates
    predicted_footholds = predict_wys_footholds(
        env,
        bootstrap_xy=wys_bootstrap_footholds(env),
    )

    # -- Transform predicted footholds into map coordinates
    query_xy = wys_footholds_to_map_xy(
        predicted_footholds=predicted_footholds,
        root_pos_w=root_pos_w,
        root_quat_w=root_quat_w,
        sensor_pos_w=sensor_pos_w,
        sensor_quat_w=sensor_quat_w,
        alignment=alignment,
    )

    # -- Get observation-specific map drift
    drift = wys_observation_drift(
        env,
        include_z=include_z,
    )

    # -- Get cached patch offsets and map resolution
    offsets = get_wys_patch_offsets(env)

    resolution = sensor.cfg.pattern_cfg.resolution

    # -- Sample foothold-gated terrain heights
    height_scan = wys_height_scan(
        height_map=height_map,
        predicted_footholds=predicted_footholds,
        query_xy=query_xy,
        offsets=offsets,
        resolution=resolution,
        drift=drift,
    )

    return height_scan


@configclass
class WYSActorObservationCfg(ObservationGroupCfg):
    """Actor observations for Watch Your Step."""

    # -- Base linear velocity (3)
    base_lin_vel = ObservationTermCfg(
        func=mdp.base_lin_vel,
        noise=WYSUniformSpikeNoiseCfg(
            n_min=-0.15,
            n_max=0.15,
            spike_probability=1.0e-4,
            spike_amplitude=5.0,
        ),
        scale=1.0,
    )

    # -- Base angular velocity (3)
    base_ang_vel = ObservationTermCfg(
        func=mdp.base_ang_vel,
        noise=WYSUniformSpikeNoiseCfg(
            n_min=-0.2,
            n_max=0.2,
            spike_probability=1.0e-4,
            spike_amplitude=10.0,
        ),
        scale=0.2,
    )

    # -- Projected gravity (3)
    projected_gravity = ObservationTermCfg(
        func=mdp.projected_gravity,
        noise=Unoise(n_min=-0.05, n_max=0.05),
        scale=1.0,
    )

    # -- Velocity commands (3)
    velocity_commands = ObservationTermCfg(
        func=mdp.generated_commands,
        params={"command_name": "base_velocity"},
        scale=1.0,
    )

    # -- Relative joint positions (31)
    joint_pos = ObservationTermCfg(
        func=mdp.joint_pos_rel,
        noise=Unoise(n_min=-0.01, n_max=0.01),
        scale=1.0,
    )

    # -- Relative joint velocities (31)
    joint_vel = ObservationTermCfg(
        func=mdp.joint_vel_rel,
        noise=Unoise(n_min=-1.5, n_max=1.5),
        scale=0.05,
    )

    # -- Previous actions (31)
    actions = ObservationTermCfg(
        func=mdp.last_action,
        clip=(-10.0, 10.0),
        scale=1.0,
    )

    # -- Foothold-gated terrain scan (102)
    foothold_scan = ObservationTermCfg(
        func=wys_foothold_scan,
        params={
            "include_z": True,
            "alignment": "full",
        },
        noise=Unoise(
            n_min=-0.1,
            n_max=0.1,
        ),
        clip=(-1.0, 1.0),
    )

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class WYSCriticObservationCfg(ObservationGroupCfg):
    """Privileged critic observations for Watch Your Step."""

    # -- Base linear velocity (3)
    base_lin_vel = ObservationTermCfg(
        func=mdp.base_lin_vel,
    )

    # -- Base angular velocity (3)
    base_ang_vel = ObservationTermCfg(
        func=mdp.base_ang_vel,
        scale=0.2,
    )

    # -- Projected gravity (3)
    projected_gravity = ObservationTermCfg(
        func=mdp.projected_gravity,
    )

    # -- Velocity commands (3)
    velocity_commands = ObservationTermCfg(
        func=mdp.generated_commands,
        params={"command_name": "base_velocity"},
    )

    # -- Relative joint positions (31)
    joint_pos = ObservationTermCfg(
        func=mdp.joint_pos_rel,
    )

    # -- Relative joint velocities (31)
    joint_vel = ObservationTermCfg(
        func=mdp.joint_vel_rel,
        scale=0.05,
    )

    # -- Previous actions (31)
    actions = ObservationTermCfg(
        func=mdp.last_action,
        clip=(-10.0, 10.0),
    )

    # -- Full elevation map (693)
    height_scan = ObservationTermCfg(
        func=mdp.height_scan,
        params={
            "sensor_cfg": SceneEntityCfg("height_scanner"),
        },
        clip=(-1.0, 1.0),
    )

    # -- Foothold-gated terrain scan (102)
    foothold_scan = ObservationTermCfg(
        func=wys_foothold_scan,
        params={
            "include_z": False,
            "alignment": "full",
        },
        clip=(-1.0, 1.0),
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class WYSSystemStateObservationCfg(ObservationGroupCfg):
    """Noise-free and unscaled system state for WYS foot prediction."""

    # -- Proprioceptive state (74)
    proprioception = ObservationTermCfg(
        func=proprioceptive_state,
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class WYSSystemContactObservationCfg(ObservationGroupCfg):
    """Foot contact observations for WYS supervision."""

    # -- Left and right foot contacts (2)
    feet_contact = ObservationTermCfg(
        func=body_contact,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[
                    "left_ankle_roll_link",
                    "right_ankle_roll_link",
                ],
                preserve_order=True,
            ),
            "threshold": 1.0,
        },
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class WYSSystemPoseObservationCfg(ObservationGroupCfg):
    """World poses and base-frame foot positions for WYS supervision."""

    # -- Root world pose (7)
    base_pose_w = ObservationTermCfg(
        func=wys_base_pose_w,
    )

    # -- Left and right foot world poses (14)
    feet_pose_w = ObservationTermCfg(
        func=wys_body_pose_w,
        params={
            "asset_cfg": _wys_feet_cfg(),
        },
    )

    # -- Left and right foot positions in the base frame (6)
    feet_pos_b = ObservationTermCfg(
        func=body_pos_b,
        params={
            "asset_cfg": _wys_feet_cfg(),
        },
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


def wys_episode_start(env) -> torch.Tensor:
    """Isaac Lab sets episode lengths to zero before computing reset observations."""
    return (env.episode_length_buf == 0).float().unsqueeze(-1)


@configclass
class WYSSystemResetObservationCfg(ObservationGroupCfg):
    """Supervisor-only flag synchronized with the pose and contact frame."""

    episode_start = ObservationTermCfg(func=wys_episode_start)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class X2WatchYourStepObservationsCfg:
    """Observation groups for X2 Watch Your Step."""

    # -- Actor observations
    policy: WYSActorObservationCfg = WYSActorObservationCfg()

    # -- Critic observations
    critic: WYSCriticObservationCfg = WYSCriticObservationCfg()

    # -- System state for foot prediction
    system_state: WYSSystemStateObservationCfg = WYSSystemStateObservationCfg()

    # -- System contacts for foot prediction
    system_contact: WYSSystemContactObservationCfg = WYSSystemContactObservationCfg()

    # -- System poses for foot prediction
    system_pose: WYSSystemPoseObservationCfg = WYSSystemPoseObservationCfg()
    system_reset: WYSSystemResetObservationCfg = WYSSystemResetObservationCfg()
