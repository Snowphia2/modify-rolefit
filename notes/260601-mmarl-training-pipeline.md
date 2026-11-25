# MMARL 训练管线讲解 — MultiWalker 视角

> **写作目的**：把"按一次回车之后到底发生了什么"完整拆开，作为入门的心智地图。
> **目标读者**：第一次上手本框架、需要在 MultiWalker 上跑训练并理解流程的人。
> **写作时间**：2026-06-01

---

## 0. 全景导航

按下：

```bash
uv run python sources/new_arch/runs/.../config.py mode=TRAIN
```

之后，**三层叠加**的系统开始工作：

```
┌─────────────────────────────────────────────────────┐
│ 配置层：HydraRunConfig  →  ExperimentConfig         │  ← 你写
├─────────────────────────────────────────────────────┤
│ 编排层：CustomizedEnv.run() → Entrypoint.run()      │  ← 框架
├─────────────────────────────────────────────────────┤
│ 引擎层：HARL Runner（MAPPO 算法）                   │  ← 算法
└─────────────────────────────────────────────────────┘
```

下面按"现象 → 本质 → 哲学 → 回到现象"四层逐次下潜再回归。

---

## 1. 现象层：你看得见的

启动后控制台和文件系统出现的事情：

1. 控制台开始周期性打印：`episode 1 / 2 / 3 ... reward = X`
2. 出现新目录 `sources/new_arch/results/YYMMDD/<timestamp>/train/`，内含：
   - `customized_env_snapshot/`：本次实验所用 CustomizedEnv 的源码拷贝
   - `config_snapshot.py`：本次运行的 `config.py` 拷贝
   - `result/`：tensorboard 日志 + checkpoint
3. 隔 `eval_interval` 个 episode 打印一次评估结果
4. 训到 `num_env_steps` 用完为止（或 Ctrl+C）

够直白。但这是**结果**，不是**机制**。下沉。

---

## 2. 本质层：调用栈拆解

### 2.1 编排层：CustomizedEnv 和 Entrypoint

入口 `config.py` 长这样（极简）：

```python
@dataclass
class RunConfig(TransientBaselineRunConfig):
    mode = RunMode.TRAIN

@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    MultiWalkerTransientBaselineEnv.run(cfg)
```

`MultiWalkerTransientBaselineEnv.run(cfg)`（实际在 `BaseCustomizedEnv.run`）做的事：

1. **路径推断**：通过调用栈找到 `config.py` 的位置，推导 results / logs 目录
2. **快照**：把 `customized_env/` 整个目录拷到 results
3. **配置转换**：`cfg.to_experiment()` 把 Hydra dataclass 转成强类型 `ExperimentConfig`
4. **取 Entrypoint**：根据 `mode` 从 `EntrypointBundle` 取 `TrainEntrypoint`
5. **调用 `TrainEntrypoint.run(exp_name, mnemonic)`**

`TrainEntrypoint.run()`（`packages/MMARL/mmarl/framework/core/runtime/entrypoints/train.py:110`）：

1. 建 results 目录
2. 启动 wandb（如果开了）
3. **构造 HARL Runner**——关键的边界转换点：把 MMARL 配置转成 HARL 那套 dict
4. `runner.run()` 把控制权交给算法引擎

### 2.2 引擎层：MAPPO 的训练循环

`packages/HARL/harl/runners/on_policy_base_runner.py:235` 的 `run()`，**整个 MAPPO 训练的心脏**：

```python
for episode in range(1, episodes + 1):
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 阶段 A：rollout（采数据）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    for step in range(episode_length):
        actions = self.collect(step)          # 策略网络出动作
        obs, rewards, dones, ... = envs.step(actions)  # 环境推进
        self.insert(data)                     # 塞进 buffer

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 阶段 B：学习
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    self.compute()                            # 算 GAE returns
    actor_train_infos, critic_info = self.train()  # PPO 多轮 epoch 更新

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 阶段 C：评估 & 保存
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    if episode % eval_interval == 0:
        self.eval()
        if better: self.save()
```

**两条数据流**：
- **rollout 流**：`actor(obs) → action → env.step → reward → buffer`
- **学习流**：`buffer → GAE → loss → backward → actor/critic 参数更新`

**episode 数怎么算**：
```
episodes = num_env_steps / episode_length / n_rollout_threads
```
默认 `num_env_steps=40_000_000`、`episode_length=200`、`n_rollout_threads=20` →
`episodes = 10_000`。每个 episode 收 200 步 × 20 线程 = 4000 transitions，PPO 跑几个 epoch 把这批数据学完，然后**丢掉**。

> **on-policy 不复用旧数据**——这就是 MAPPO 比 off-policy（如 HASAC）慢的根本原因；但好处是稳。多智能体里"稳"压倒"快"。

### 2.3 MMARL 框架：Hook 织进 step

HARL 自己就能跑——MMARL 的价值在于**把 Hook 织进 `env.step()`**。

`packages/MMARL/mmarl/framework/core/env/interface_with_plugins_base.py:107`，每次 `envs.step()` 实际上是：

```
Event.before_step    ┐
Playbook.before_step │ ← 在动作落地前改环境（注入扰动、切阶段）
─────────────────────
真 step（PettingZoo）  ← MAPPO 看到的就是这一步的结果
─────────────────────
Event.after_step     ┐
Playbook.after_step  │ ← 修 reward、记录扰动状态
Metric.step          ┘ ← 记账（waiting_time / 电压违约 / 跌倒率）
```

`reset()` 同理：
```
on_reset hooks（Event + Playbook）  ← 动态设置地形等
─────────────────────
真 reset（PettingZoo）
─────────────────────
Metric.reset（不清空累积，preserve_on_reset=True）
```

### 2.4 三种插件的角色

| 插件 | 抽象层次 | 写在哪里 | 典型例子 |
|---|---|---|---|
| **Event** | 原子动作 | `envs/multiwalker/mmarl/events/` | `friction_change_event.py`：第 N 步把摩擦改成 X |
| **Playbook** | 剧本（编排多个 Event） | `customized_envs/.../overrides/` 或 env 自带 | `curriculum_playbook`：前 20M 步无扰动，20-30M 步加 weight |
| **Metric** | 只读观察者 | `envs/.../mmarl/metrics/` | `waiting_time` / `voltage_violation`：记账，不改环境 |

**关键约束**：Metric 只读，不能改 obs / reward。Event 和 Playbook 都可以写——但区别是 Event 是"做一件事"，Playbook 是"按时间表调度多件事"。

---

## 3. 哲学层：为什么是这个形状

### 3.1 训练 = 反馈控制

强化学习本质是个**控制论问题**：策略 π 在环境里行动 → 产生数据 → 数据反过来塑造策略。所有"训练算法"都在解一个事——**怎么用有限的环境交互最快地改进策略**。

- **on-policy**（MAPPO）：每批数据用完就扔，老实但慢
- **off-policy**（HASAC）：数据进 replay buffer 反复用，激进但容易崩

本框架默认 MAPPO，因为它**稳**——对多智能体场景，"稳"压倒"快"。

### 3.2 "好品味"在哪

MMARL 的设计有个 Linus 式的判断：**扰动不是算法的特殊情况，扰动是环境的本质**。

❌ **坏品味**会怎么写？

```python
def step(actions):
    obs, reward = env.step(actions)
    if cur_step == 100 and disturb_enabled:    # 特殊情况补丁
        package_mass *= 2
    if cur_step >= 5000000 and use_curriculum:  # 又一个补丁
        ...
    return obs, reward
```

✅ **好品味**：把"什么时候扰动、扰动什么"提到 `Playbook` 这个一等公民里，让 `step()` 主流程永远只有一句"叫 hook、走核心、再叫 hook"。

> **新加一种扰动 = 写一个 Event 类，零侵入**。

### 3.3 配置即代码

`HydraRunConfig` 是 dataclass，不是 dict。这不是审美问题，是**类型安全和重构能力**问题——你改一个字段名，IDE 立刻知道哪些地方挂了。dict 字符串 key 一改就是运行时炸。

### 3.4 快照机制 = 可复现性的源头

`SnapshotManager` 在训练开始前把整个 `customized_env/` 目录拷进 results——**实验的源代码和实验的结果绑在一起**。三个月后回头看 `results/260118/.../`，里面是当时的 Event、Playbook、Config 全套，复现实验不用考古 git。

---

## 4. 回到现象：动手入门路径

### 4.1 7 个文件，按这个顺序读

| 步 | 文件 | 看什么 |
|---|---|---|
| 1 | `sources/new_arch/runs/.../config.py` | 入口长什么样（极简） |
| 2 | `packages/MMARL_custom/.../multiwalker_transient_baseline/exp_config.py` | 一个 CustomizedEnv 怎么配出来 |
| 3 | `packages/MMARL/.../runtime/customized_env.py` 的 `run()` | 编排层怎么调度 |
| 4 | `packages/MMARL/.../runtime/entrypoints/train.py` 的 `run()` | TrainEntrypoint 怎么造 runner |
| 5 | `packages/HARL/harl/runners/on_policy_base_runner.py:235` 的 `run()` | **真正的训练循环** |
| 6 | `packages/MMARL/.../env/interface_with_plugins_base.py:107` 的 `step()` | Hook 怎么织进去 |
| 7 | `packages/MMARL/.../envs/multiwalker/mmarl/events/friction_change_event.py` | 一个 Event 的实现样本 |

读完这 7 个文件你就拥有了完整心智模型：**配置 → 编排 → 引擎循环 → Hook 注入 → 一个具体扰动**。

### 4.2 默认训练参数速查

`packages/MMARL/mmarl/framework/core/configs/configs.py` 中 `TrainConfig` 的默认值：

| 参数 | 默认值 | 含义 |
|---|---|---|
| `n_rollout_threads` | 20 | 并行环境数 |
| `num_env_steps` | 40_000_000 | 总训练步数（4000 万） |
| `episode_length` | 200 | 每个 rollout 收多少步 |
| `log_interval` | 5 | 每几个 episode 打一次训练日志 |
| `eval_interval` | 10 | 每几个 episode 评一次 |
| `use_valuenorm` | True | 价值函数归一化 |
| `use_proper_time_limits` | True | 区分 truncation vs termination |

### 4.3 短促冒烟训练的 Hydra 覆盖示例

跑 `multiwalker_transient_baseline`、5 万步、关 wandb、4 线程：

```bash
uv run python sources/new_arch/runs/260102/transient_baseline/config.py \
    mode=TRAIN \
    train_algo_cfg.train.num_env_steps=50000 \
    train_algo_cfg.train.n_rollout_threads=4 \
    train_algo_cfg.train.episode_length=200 \
    train_algo_cfg.train.eval_interval=5 \
    wandb.enabled=false
```

冒烟成功的标志：
1. 控制台正常打 `episode N / reward = X`
2. `results/.../train/` 目录被创建，里面有 `customized_env_snapshot/`
3. 训练正常退出（无 traceback）

---

## 5. 一句话总结

> **配置告诉框架要跑什么，编排把组件拼起来，引擎跑 PPO 循环，Hook 把场景织进 step；快照保证三个月后还能复现。**

这套设计的核心信念是**算法和场景解耦**——同一个 MAPPO，跑 baseline 还是跑 curriculum，差别只在你挂哪些 Playbook，不动算法一行代码。

---

## 附录 A：MRO 速查

### 环境层
```
MMARLMultiWalkerEnv
    → MultiWalkerEnvInterface
        → EnhancedMMARLEnv（带 Hook 的 step/reset）
            → MMARLEnv（核心抽象）
```

### CustomizedEnv 层
```
HydraRunConfig (Hydra 配置 dataclass)
    ↓ to_experiment()
ExperimentConfig (强类型)
    ↓
BaseCustomizedEnv
    ├── get_entrypoints() → EntrypointBundle
    │   ├── train: BaseTrainEntrypoint
    │   ├── eval: BaseEvalEntrypoint
    │   └── render: BaseRenderEntrypoint
    └── run(cfg) → SnapshotManager → Entrypoint.run()
```

## 附录 B：配置流转的两个边界

**上层边界**（MMARL 进 HARL）：
```
ExperimentConfig → BaseEntrypoint._to_harl_config() → env_cfg.to_harl_env_args() → dict
```

**下层边界**（MMARL 进 PettingZoo）：
```
MMARL Config（强类型）→ cfg.to_harl_env_args() → dict → PettingZoo
```

**原则**：MMARL 内部全程使用强类型 Config，**只在边界处转 dict**。
