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

```bash
python scripts/isaaclab3_migration/run.py train \
    --task X2-WatchYourStep-v0 --device cuda:0 --viz none \
    --num_envs 4096 --max_iterations 40000 --seed 42 \
    agent.logger=tensorboard agent.experiment_name=x2_wys_v1 agent.save_interval=500
```

续训时增加 --checkpoint 并指定可信的 model_*.pt 文件。--max_iterations 是追加轮数。TensorBoard 日志位于 logs/rsl_rl/x2_wys_v1/。同时保留关联的 foot_model_*.pt 文件。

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
