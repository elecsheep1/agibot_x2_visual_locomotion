# 6.8.6　X2 WYS 断点恢复手敲指南

从 x2_visual_locomotion 根目录开始。下面的 config/x2/ 与 wys_foot_pred/ 均相对于 `source/x2_visual_locomotion/x2_visual_locomotion/tasks/manager_based/locomotion/`。只加载自己信任的训练文件。以下示例针对本机 RSL-RL 的保存语义，编号 5000 对应已完成 5001 轮，接下来从 5001 开始。保持每轮 24 步以及原来的调度配置。

## 1. 注册 WYS 配置字段

在 `config/x2/watch_your_step_env_cfg.py` 的 `X2WatchYourStepEnvCfg` 类说明下添加这四个字段。它们是运行时传入的配置，避免把旧运行的值带到新任务中。

```python
    wys_ppo_checkpoint: str | None = None
    wys_fpm_train: bool = True
    wys_resume_steps: int = 0
    wys_resume_model: str | None = None
```

## 2. 编写 WYS 专用 Runner

新建 `scripts/rsl_rl/wys_runner.py`。在创建环境前只在 CPU 读取恢复信息。新格式明确记录固定落脚点或实际模型，旧格式回退到 6.8.5。路径相对 PPO 文件保存，因此同目录一起移动仍可用。

```python
from pathlib import Path
import os

import torch
from rsl_rl.runners import OnPolicyRunner

from x2_visual_locomotion.tasks.manager_based.locomotion.wys_foot_pred.supervisor import (
    foot_model_for_checkpoint,
)


def prepare_wys_resume(cfg, agent, checkpoint, *, training):
    cfg.wys_fpm_train = training
    cfg.wys_ppo_checkpoint = None
    cfg.wys_resume_steps = 0
    cfg.wys_resume_model = None
    if checkpoint is None:
        return

    path = Path(checkpoint).resolve()
    saved = torch.load(path, map_location="cpu", weights_only=True)
    cfg.wys_ppo_checkpoint = str(path)
    meta = (saved.get("infos") or {}).get("wys")
    if meta is None:
        cfg.wys_resume_steps = (int(saved["iter"]) + 1) * agent.num_steps_per_env
        cfg.wys_resume_model = foot_model_for_checkpoint(path)
        return

    if meta["rollout"] != agent.num_steps_per_env:
        raise ValueError("WYS rollout length changed since the checkpoint")
    cfg.wys_resume_steps = int(meta["step_count"])
    if cfg.wys_resume_steps <= 0:
        raise ValueError("Invalid WYS step count")
    if meta["model"] is not None:
        model = (path.parent / meta["model"]).resolve()
        if not model.is_file():
            raise FileNotFoundError(model)
        cfg.wys_resume_model = str(model)


class WYSOnPolicyRunner(OnPolicyRunner):
    def save(self, path, infos=None):
        sup = getattr(self.env.unwrapped, "_wys_supervisor", None)
        if sup is not None:
            infos = dict(infos or {})
            infos["wys"] = {
                "step_count": sup.step_count,
                "rollout": sup.num_steps_per_iter,
                "model": (
                    os.path.relpath(sup.model_path, Path(path).resolve().parent)
                    if sup.model_path is not None else None
                ),
            }
        super().save(path, infos)

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        infos = super().load(path, load_cfg, strict, map_location)
        if load_cfg is None or load_cfg.get("iteration", False):
            self.current_learning_iteration += 1
        return infos
```

## 3. 在创建环境前读入恢复信息

在 `scripts/rsl_rl/runtime.py` 现有的 `from x2_visual_locomotion import CREF_TASK, TASK` 下面增加 `from x2_visual_locomotion.tasks.manager_based.locomotion.config.x2 import WYS_TASK`。然后在 `configured()` 的 `handle_deprecated_rsl_rl_cfg(...)` 之后、`main(...)` 之前插入下面代码，确保训练和回放都在 `gym.make()` 之前配置好恢复信息。

```python
        if args.task == WYS_TASK:
            from wys_runner import prepare_wys_resume
            prepare_wys_resume(env_cfg, agent_cfg, args.checkpoint, training=training)
```

## 4. 只为 WYS 选择新 Runner

在 `scripts/rsl_rl/train.py` 中把 `from runtime import ROOT, run` 改为 `from runtime import ROOT, WYS_TASK, run`。将原来的 `runner = OnPolicyRunner(...)` 一行换成下方代码。保留后面的 `runner.load(...)`。Play 用原 Runner 即可。

```python
            runner_cls = OnPolicyRunner
            if args.task == WYS_TASK:
                from wys_runner import WYSOnPolicyRunner
                runner_cls = WYSOnPolicyRunner
            runner = runner_cls(env, agent_cfg.to_dict(), log_dir=str(log_dir), device=agent_cfg.device)
```

## 5. 让 Play 关闭 FPM 在线训练

在 `wys_foot_pred/supervisor.py` 初始化方法中替换 `self.train = train`。顺手把 `# -- Current training directory` 注释缩进对齐。

```python
        self.train = train and getattr(env.cfg, "wys_fpm_train", True)
```

## 6. 恢复模型和计数

在同一个初始化方法中，替换原来从 `if checkpoint is not None:` 到 `self.buffers = None` 的整段。之前的 `checkpoint = getattr(...)` 保留。新环境的物理计数从零开始，恢复时不把第零步的维度探测或 reset 重复计入。

```python
        restored = getattr(env.cfg, "wys_resume_steps", 0)
        if restored:
            self.model_path = env.cfg.wys_resume_model
        elif checkpoint is not None:
            self.model_path = foot_model_for_checkpoint(checkpoint)
        else:
            self.model_path = (
                latest_foot_model(self.log_dir)
                or latest_foot_model(self.load_run_dir)
            )

        self.model_ready = self.model_path is not None
        self.warm_started = self.model_ready
        self.step_count = restored
        self.last_sim_step = 0 if restored else -1
        self.buffers = None

        # Do not train on the tail of a window interrupted by a restart.
        self._skip_until = 0
        if self.train and restored > self.bootstrap_steps:
            phase = (restored - self.bootstrap_steps) % self.refit_steps
            if phase < self.record_steps:
                self._skip_until = restored - phase + self.refit_steps
```

## 7. 跳过中途丢失的采集窗口

在 `pre_step()` 中用下面的判断替换原来的 Bootstrap 提前返回判断。必须放在 `self.step_count += 1` 之后，原来的 phase 计算、采集和拟合代码不变。

```python
        if self.step_count <= self.bootstrap_steps or self.step_count < self._skip_until:
            return
```

## 8. 验证

```bash
conda activate env_isaaclab_6_0
python scripts/check/check_wys_resume.py
python scripts/check/check_wys_foot_model_lookup.py
python scripts/check/check_wys_supervisor_schedule.py
python scripts/check/check_wys_supervisor_record.py --strict
python scripts/check/check_wys_supervisor_lifecycle.py
```

## 对齐约定与边界

- 新 Checkpoint 保存 `infos["wys"]`，其中 `model=None` 明确表示固定落脚点。已登记的模型丢失时应报错。复制训练目录时要一起保留引用到的 FPM 文件，包括可能位于前一次运行目录中的文件。
- 旧 Checkpoint 没有这些字段，按文件名匹配，用 `(iter+1)*24` 估算进度。前提是从零开始、训练步长保持一致且没有重复的迭代编号。旧版初始化探测也可能带来一步偏差。不能由旧文件还原丢失的轨迹或精确的历史模型关联。
- 假设从恢复后的新环境开始，仿真计数器从 0 起。保留从零训练时官方计步逻辑。计数按 Supervisor 实际值保存，不按 PPO 编号覆盖。恢复时不重新计入第 0 步。
- 不保存未完成的轨迹。中断于采集窗口时，等到下一个完整窗口才采集。这可能推迟近一个 Refit 周期。没有可用模型时期间继续使用固定落脚点。这里不会恢复物理世界、随机数状态或逐帧轨迹。
- 6.9 接入观测时，用 `env._wys_supervisor` 持有唯一的 Supervisor，Actor 和 Critic 共用，首次调用时创建。当前观测还只用固定落脚点，未挂载 Supervisor 前保存的 PPO 文件不会带上 WYS 字段。验证脚本显式挂载实例以测试读写。
- 当前训练入口的 `--max_iterations` 是本次继续训练的轮数。要从 model_5000.pt 训练到 model_9999.pt，应再执行 4999 轮。

