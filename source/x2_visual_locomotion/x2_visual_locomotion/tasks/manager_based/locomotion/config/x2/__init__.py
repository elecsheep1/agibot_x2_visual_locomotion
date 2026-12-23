"""Register X2 variants without eagerly importing simulation modules."""
import gymnasium as gym

TASK = "X2-Ultra-Visual-Rough-v0"
CREF_TASK = "X2-Velocity-CReF-v0"
WYS_TASK = "X2-WatchYourStep-v0"

WYS_PLAY_TASK = "X2-WatchYourStep-Play-v0"

WYS_V4_TASK = "X2-WatchYourStep-V4-v0"
WYS_V4_PLAY_TASK = "X2-WatchYourStep-V4-Play-v0"
WYS_V5_TASK = "X2-WatchYourStep-V5-v0"
WYS_V5_PLAY_TASK = "X2-WatchYourStep-V5-Play-v0"
WYS_PLAY_FOR = {
    WYS_TASK: WYS_PLAY_TASK,
    WYS_V4_TASK: WYS_V4_PLAY_TASK,
    WYS_V5_TASK: WYS_V5_PLAY_TASK,
}

TASKS = {
    WYS_V4_TASK: (
        "watch_your_step_env_cfg:X2WatchYourStepV4EnvCfg",
        "rsl_rl_watch_your_step_cfg:X2WatchYourStepV4RunnerCfg",
    ),
    WYS_V4_PLAY_TASK: (
        "watch_your_step_env_cfg:X2WatchYourStepV4PlayEnvCfg",
        "rsl_rl_watch_your_step_cfg:X2WatchYourStepV4RunnerCfg",
    ),
    WYS_V5_TASK: (
        "watch_your_step_env_cfg:X2WatchYourStepV5EnvCfg",
        "rsl_rl_watch_your_step_cfg:X2WatchYourStepV5RunnerCfg",
    ),
    WYS_V5_PLAY_TASK: (
        "watch_your_step_env_cfg:X2WatchYourStepV5PlayEnvCfg",
        "rsl_rl_watch_your_step_cfg:X2WatchYourStepV5RunnerCfg",
    ),
    "X2-Velocity-Flat-v0": (
        "flat_env_cfg:X2FlatEnvCfg",
        "rsl_rl_ppo_cfg:X2FlatRunnerCfg",
    ),
    "X2-Velocity-Rough-v0": (
        "rough_env_cfg:X2RoughEnvCfg",
        "rsl_rl_ppo_cfg:X2RoughRunnerCfg",
    ),
    TASK: (
        "visual_env_cfg:X2VisualEnvCfg",
        "rsl_rl_ppo_cfg:X2RunnerCfg",
    ),
    CREF_TASK: (
        "visual_env_cfg:X2VisualEnvCfg",
        "rsl_rl_cref_cfg:X2CReFRunnerCfg",
    ),
    WYS_PLAY_TASK: (
        "watch_your_step_env_cfg:X2WatchYourStepPlayEnvCfg",
        "rsl_rl_watch_your_step_cfg:X2WatchYourStepRunnerCfg",
    ),
    WYS_TASK: (
        "watch_your_step_env_cfg:X2WatchYourStepEnvCfg",
        "rsl_rl_watch_your_step_cfg:X2WatchYourStepRunnerCfg",
    ),
}

for task, (env, agent) in TASKS.items():
    gym.register(
        id=task,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.{env}",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.{agent}",
        },
    )
