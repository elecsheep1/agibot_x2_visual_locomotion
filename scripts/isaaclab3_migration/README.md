# Isaac Lab v3.0.0 正式版迁移

从项目根目录运行。此目录的入口只在本次 Python 进程内适配旧版项目，保留原始文件路径、机器人资产、日志目录和 Checkpoint 关联。无需修改 Isaac Lab 安装或覆盖原入口。请在已安装 Isaac Sim、PhysX 和 RSL-RL 的正式版环境中执行。

```bash
conda activate env_isaaclab_3_0
python scripts/isaaclab3_migration/run.py configs
python scripts/isaaclab3_migration/run.py resolve --device cuda:0 --viz none --num_envs 4096
python scripts/isaaclab3_migration/run.py joint --device cuda:0 --viz none --num_envs 64 --seed 42
```

默认选用 X2-WatchYourStep-v0 和 physics=isaacsim_physx。正式版的 physics=physx 是自动选择后端的预设。使用明确的 Kit PhysX 预设可以沿用原有传感器和外力逻辑。joint 会缩短采集周期并执行 6 轮 PPO、2 次 FPM 拟合。该检查的权重只用于验收。

## V4 独立实验

显式选择 `X2-WatchYourStep-V4-v0`。对应回放任务为 `X2-WatchYourStep-V4-Play-v0`，使用 play 命令时可自动映射。原任务仍使用 V3 配置。V4 使用 V1 的 31 关节 PD 和原有腿部增益随机化，默认日志目录为 `logs/rsl_rl/x2_wys_v4`，每 500 轮保存一次。训练与回放应使用同一任务版本。

```bash
python scripts/isaaclab3_migration/run.py joint --task X2-WatchYourStep-V4-v0 --device cpu --viz none --seed 42
python scripts/isaaclab3_migration/run.py train --task X2-WatchYourStep-V4-v0 --device cuda:0 --viz none --num_envs 4096 --max_iterations 40000 --seed 42 agent.logger=tensorboard
```

Actor 使用最近两个控制帧的相对关节速度和归一化 Intent。Intent 是位置及目标速度限制后的目标，随后投影到 PD 力矩允许的范围。目标速度与力矩比例均为 0.98。区间无交集时优先满足位置及目标速度约束。Critic 和 FPM 保留原输入。

TensorBoard 中 `Action/` 使用 50 Hz 下 10 帧窗口的奇偶均值差，排除跨 Reset 窗口。该统计量可用于筛查交替波动，其他频率也可能贡献。原始动作单位为策略输出，意图和发送目标用 rad，关节速度用 rad/s。`Limiter/` 记录裁剪、冲突比例及目标修正量。`Torque/` 统计每次 apply_actions 入口估算的 PD 需求与模型力矩上限之比，saturation_rate 表示需求达到或超过上限的样本比例。隐式驱动求解后的实际力矩和硬件实测力矩需要单独验证。

## V3 正式训练

WYS 训练和 PLAY 默认采用 X2 走跑策略的 29 个关节增益，两个头部关节保持 2/0.2。训练保留 ±5% 的腿部 PD 随机化。V3 请从头训练。仅更换腿部 PD 的 V2 对应提交 8e27d82。回放或续训 V1 时若需保留原动力学，使用 96a7c87 版本。

可运行 `python scripts/isaaclab3_migration/run.py pd --device cpu --viz none --seed 42` 检查 PhysX 增益及重置。

```bash
python scripts/isaaclab3_migration/run.py train \
    --task X2-WatchYourStep-v0 --device cuda:0 --viz none \
    --num_envs 4096 --max_iterations 40000 --seed 42 \
    agent.logger=tensorboard agent.experiment_name=x2_wys_v3_walk29 agent.save_interval=500
```

续训时增加 --checkpoint 并指定可信的 model_*.pt 文件。--max_iterations 是追加轮数。TensorBoard 日志位于 logs/rsl_rl/x2_wys_v3_walk29/。同时保留关联的 foot_model_*.pt 文件。

```bash
python scripts/isaaclab3_migration/run.py play \
    --task X2-WatchYourStep-Play-v0 --device cuda:0 --viz none \
    --num_envs 4 --steps 100 --checkpoint /path/to/model_1000.pt
```

## 维护

- 速度任务迁到 isaaclab_tasks.core.velocity，启动器迁到 isaaclab.app。
- resolve_task_config 负责预设解析和 Hydra 参数覆盖。
- 速度命令、启动事件及重力辅助兼容整批 slice 索引。
- 若原始模块改动，请重新执行 compile、configs 和 joint 检查。
- 自定义踏石、坑洞地形按正式版接口返回高度和原点。保留旧版地形中心与中心 2 米见方区域的最大高度，并抵消边框偏移。

## 训练机验收

在 Isaac Lab v3.0.0、RSL-RL 5.5.1 和 RTX 4090 上通过以下短测。

- 64 环境联合测试完成 6 轮 PPO、120 次优化器更新和 2 次 FPM 拟合，检查真实回合边界和 TensorBoard 指标。
- 4096 环境使用正式调度完成 3 轮训练，生成权重、配置和事件文件。此测试未跑到第 500 轮后的首次 FPM 拟合。
- 4 环境加载联合测试的 model_5.pt 和 foot_model_5.pt，完成 16 步回放。

通过 SSH 长时间训练时，可在项目根目录激活环境后运行以下命令。首次创建 4096 个环境可能需要几分钟。避免与上面的前台命令重复启动。

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p logs
log="logs/x2_wys_v3_walk29_$(date +%Y%m%d_%H%M%S).log"
nohup python -u scripts/isaaclab3_migration/run.py train \
    --task X2-WatchYourStep-v0 --device cuda:0 --viz none \
    --num_envs 4096 --max_iterations 40000 --seed 42 \
    agent.logger=tensorboard agent.experiment_name=x2_wys_v3_walk29 agent.save_interval=500 \
    > "$log" 2>&1 < /dev/null &
echo "PID=$! LOG=$log"
tail -f "$log"
```
