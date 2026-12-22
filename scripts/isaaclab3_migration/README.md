# Isaac Lab v3.0.0 正式版迁移

从项目根目录运行。此目录的入口只在本次 Python 进程内适配旧版项目，保留原始文件路径、机器人资产、日志目录和 Checkpoint 关联。无需修改 Isaac Lab 安装或覆盖原入口。请在已安装 Isaac Sim、PhysX 和 RSL-RL 的正式版环境中执行。

```bash
conda activate env_isaaclab_3_0
python scripts/isaaclab3_migration/run.py configs
python scripts/isaaclab3_migration/run.py resolve --device cuda:0 --viz none --num_envs 4096
python scripts/isaaclab3_migration/run.py joint --device cuda:0 --viz none --num_envs 64 --seed 42
```

默认选用 X2-WatchYourStep-v0 和 physics=isaacsim_physx。正式版的 physics=physx 是自动选择后端的预设。使用明确的 Kit PhysX 预设可以沿用原有传感器和外力逻辑。joint 会缩短采集周期并执行 6 轮 PPO、2 次 FPM 拟合。该检查的权重只用于验收。

## 正式训练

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
