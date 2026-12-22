# AgiBot X2 Visual Locomotion

在 **AgiBot X2 Ultra v1.4.0（旗舰焕新版）** 上复现 [Watch Your Step](https://leggedrobotics.github.io/watch-your-step/)。项目使用 Isaac Lab、PhysX 和 RSL-RL 联合训练全身行走策略与落脚点预测模型（FPM），同时保留盲走和深度相机基线，方便比较感知方式。

所有共用 [X2 机器人配置](source/x2_visual_locomotion/x2_visual_locomotion/assets/x2_ultra_v140_cfg.py) 的任务默认使用 29 个走跑关节增益，两个头部关节保持 2/0.2。复现仅更换腿部 PD 的 V2 请使用提交 `8e27d82`。复现 V1 动力学请使用提交 `96a7c87`。正式版训练请参考 [Isaac Lab 3.0 迁移说明](scripts/isaaclab3_migration/README.md)。

**当前进度**　已验证 CPU / CUDA 短程联合训练、跨设备续训、模型热更新和回放。4096 环境已完成短程 PPO 测试。完整 40000 轮训练、收敛表现和实机部署仍待验证。仓库包含机器人 USD 资产，未提供预训练权重。

[环境准备](#环境准备) · [快速验证](#快速验证) · [训练](#训练) · [回放与续训](#回放与续训) · [观测和调度](#观测和调度) · [许可](#许可)

## 环境准备

本地验证使用 Linux、Python 3.12、Isaac Sim 6.0.1、[Isaac Lab v3.0.0-beta2.patch1](https://github.com/isaac-sim/IsaacLab/tree/ffff603eafc6b74264a5261cc0183d6a65390d78)、PyTorch 2.11 和 RSL-RL 5.0.1。建议使用独立环境，先按对应版本的 Isaac Lab 安装说明准备 Isaac Sim、PhysX、Isaac Lab Tasks 和 RSL-RL。项目的 pyproject.toml 只负责打包本地代码与资产。

在已激活的 Isaac Lab Python 环境中运行以下命令。后续命令均从仓库根目录执行。

```bash
git clone https://github.com/elecsheep1/agibot_x2_visual_locomotion.git
cd agibot_x2_visual_locomotion
python -m pip install -e ./source/x2_visual_locomotion
python -c "import isaaclab, isaaclab_tasks, isaaclab_rl, rsl_rl, torch, tensorboard"
python scripts/check/check_configs.py
```

最后一条命令检查任务注册和配置，无需启动仿真。如需绘制轨迹，请在同一环境中安装 Matplotlib。

## 快速验证

先验证真实回合边界、模型切换与共享缓存，再启动短程 PhysX 联合训练。

```bash
python scripts/check/check_wys_episode_boundaries.py
python scripts/check/check_wys_fpm_cache.py
python scripts/check/check_wys_joint_training.py \
    --task X2-WatchYourStep-v0 --device cpu --viz none --seed 42 physics=physx
```

联合测试默认创建 20 个 CPU 环境，临时缩短采集调度，在 6 轮 PPO 内完成两次 FPM 拟合。通过时输出 `WYS JOINT PASS`，报告、TensorBoard 事件和测试权重位于 `logs/wys_joint_check/<时间戳>/`。测试权重只用于检查训练流程。

## 训练

**请显式传入任务名。** 省略 `--task` 时默认启动深度相机基线。

| Task ID | 用途 |
| --- | --- |
| `X2-WatchYourStep-v0` | WYS 联合训练，双脚局部高程感知 |
| `X2-WatchYourStep-Play-v0` | WYS 独立回放，仅供推理 |
| `X2-Velocity-Flat-v0` | 平地盲走 PPO |
| `X2-Velocity-Rough-v0` | 粗糙地形盲走，Critic 使用高程图 |
| `X2-Ultra-Visual-Rough-v0` | 深度视觉 PPO，Actor 使用 48 × 64 深度图 |
| `X2-Velocity-CReF-v0` | 配置占位，未开放训练与回放 |

以下示例每 500 轮保存一次权重，覆盖配置默认的 5000 轮。初次检查显存时可以将环境数和迭代数分别改为 64 和 3。

```bash
python scripts/rsl_rl/train.py \
    --task X2-WatchYourStep-v0 --device cuda:0 --viz none \
    --num_envs 4096 --max_iterations 40000 --seed 42 \
    physics=physx agent.logger=tensorboard \
    agent.experiment_name=x2_wys_v3_walk29 agent.save_interval=500
```

默认每轮采集 24 个控制步，前 500 轮使用固定落脚点。随后采集约 50 万条观测，拟合 FPM 后自动切换到模型预测，之后每 500 轮重新拟合。4096 环境首次拟合在第 12123 个控制步触发。默认调度至少需要 42 个环境才能在两次拟合之间容纳采集窗口。小规模功能验证请使用上面的联合测试脚本。

### 日志与模型

```bash
tensorboard --logdir logs/rsl_rl/x2_wys_v3_walk29 --port 6007
```

| 输出 | 内容 |
| --- | --- |
| `params/env.yaml`、`params/agent.yaml` | 本次环境及 PPO 配置 |
| `model_<迭代>.pt` | 策略、价值网络、优化器、Supervisor 计数和 FPM 相对路径 |
| `foot_model_<迭代>.pt` | 包含输入归一化参数的 TorchScript 模型 |
| `FPM/train_huber`、`FPM/val_huber` | 每次拟合结束时的训练及验证损失，逐 Epoch 曲线在 `FPM_epoch/` |
| `FPM/samples`、`FPM/excluded_transitions` | 有效训练对与剔除的跨回合状态对数量 |
| `FPM/mean_radius_m`、`FPM/max_abs_xy_m` | 推理启用后每个 rollout 的预测距离统计，单位米 |

## 回放与续训

将下面的路径替换为实际生成的可信 Checkpoint。PPO 与 FPM 的编号可能不同。迁移时需要保留关联文件的相对位置，尤其是续训目录引用了上一次训练的 FPM 时。

```bash
CKPT="logs/rsl_rl/x2_wys_v3_walk29/替换为运行目录/model_1000.pt"

python scripts/rsl_rl/play.py \
    --task X2-WatchYourStep-Play-v0 --checkpoint "$CKPT" \
    --num_envs 4 --steps 1000 --device cuda:0 --viz kit physics=physx
```

无窗口回放用 `--viz none`，CPU 回放用 `--device cpu`。回放传入原训练任务名也会自动选用 PLAY。默认 32 个环境、40 秒回合，关闭策略观测噪声、地图漂移、重力辅助、推力、持续扰动、PD 增益和关节摩擦随机化。保留质量、质心及初始状态随机化。回放期间 FPM 冻结，Bootstrap 权重仍使用固定落脚点。

续训时 `--max_iterations` 表示本次追加的轮数。恢复 PPO 优化器、训练计数与关联模型，不恢复物理现场。中断时尚未采完整的轨迹窗口会跳过。

```bash
python scripts/rsl_rl/train.py \
    --task X2-WatchYourStep-v0 --checkpoint "$CKPT" \
    --device cuda:0 --viz none --num_envs 4096 --max_iterations 1000 \
    physics=physx agent.experiment_name=x2_wys_v3_walk29 agent.save_interval=500
```

## 观测和调度

FPM 根据本体状态和速度指令预测左右脚在基座坐标系下的连续 XY 坐标。坐标变换后，策略从躯干 RayCaster 的高程图中分别采样两个 7 × 7 区域。两个观测组共享预测，Actor 额外加入高度漂移和观测噪声。

| 接口 | 维度 | 组成 |
| --- | ---: | --- |
| Actor | 207 | 74 维状态、31 维历史动作、102 维落脚点与局部地形 |
| Critic | 900 | 另含 33 × 21 完整高程图，栅格间隔 0.05 m |
| FPM 输入与输出 | 74 → 4 | 无噪声状态 → 左脚 X、Y 和右脚 X、Y |
| 监督观测 | 2 + 27 + 1 | 足部接触、位姿、真实回合起点标记 |
| 全身动作 | 31 | 默认关节角加上 0.25 倍策略动作 |

`system_reset` 与状态、接触和位姿同步采集。监督标签在真实回合边界截断，并剔除跨回合输入目标对。仅旧离线数据缺少标记时才按位移推断 Reset。

### 代码导航

- [任务注册与配置](source/x2_visual_locomotion/x2_visual_locomotion/tasks/manager_based/locomotion/config/x2) · [X2 资产](source/x2_visual_locomotion/x2_visual_locomotion/assets)
- [训练与回放入口](scripts/rsl_rl) · [WYS Runner 与恢复逻辑](scripts/rsl_rl/wys_runner.py)
- [落脚点预测、监督标签与训练调度](source/x2_visual_locomotion/x2_visual_locomotion/tasks/manager_based/locomotion/wys_foot_pred) · [地形采样与奖励](source/x2_visual_locomotion/x2_visual_locomotion/tasks/manager_based/locomotion/mdp/wys)
- [验证脚本](scripts/check) · [实机适配备忘](REAL_ROBOT_NOTES.md)

当前验证范围限于仿真。实机胸部雷达的脚下盲区、高程图冷启动和传感器外参仍需单独处理。根目录 `check.py` 生成的 `interface.json` 对应默认视觉基线。

## 许可

原创代码使用 [MIT License](LICENSE)。WYS 上游代码、Isaac Lab 模板和 AgiBot 资产各自的许可及来源见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

参考 [Watch Your Step 论文](https://arxiv.org/abs/2610.29612)、[ETH Zurich 官方实现](https://github.com/leggedrobotics/foothold-prediction-model) 和 [AgiBot X2 模型](https://github.com/AgibotTech/agibot_x2_urdf)。
