# MultiWalker 训练讨论整理

> 写作时间：2026-07-01
> 目的：把这次对话里已经确认过的事实、用户实际跑过的结果，以及下一步更合理的训练建议整理成一份可回看的笔记。

---

## 1. 这次对话里实际做了什么

这次对话围绕 `MultiWalker` 的训练、评估、渲染、结果理解，已经确认了下面这些关键事实：

1. 用户最开始关心的是：`2512` 这套代码框架里，`runs/`、训练文件、`notes/` 文档分别是什么，以及如何真正训练一次 `MultiWalker`。
2. 已经解释过 `TransientBaselineEnvConfig` 那段配置在干什么：
   - `baseline_compatible_obs=True`：训练时走原始 31 维观测；
   - curriculum playbook 只会在 20M 以后开始加扰动；
   - `to_experiment()` 会按 `mode` 选择 train/eval 对应的环境和算法配置。
3. 已经确认：`mode` 需要用大写枚举值，例如 `TRAIN`、`EVAL`、`RENDER`，不能写小写 `eval`。
4. 已经说明：checkpoint 应该传训练输出里的 `.../train/result/models` 目录，而不是直接双击某个二进制模型文件。
5. 用户已经跑过一次 eval，结果输出到：
   - `/root/2512-mmarl/sources/new_arch/results/260630/1650/10-576-pettingzoo_mw/eval`
6. 已经解释过 eval 目录里常见文件的含义：
   - `config_snapshot.py`：本次运行的入口配置快照
   - `customized_env_snapshot/`：本次运行时使用的环境代码快照
   - `result/config.json`：HARL/MMARL 最终落地配置
   - `result/metrics.json`：评估指标
   - `result/logs/summary.json`：汇总日志
   - `progress.txt`：训练或评估过程中的进度文本
7. 用户后来跑出了一条 `20M` 训练，目录是：
   - `/root/2512-mmarl/sources/new_arch/results/260630/1827/04-728-pettingzoo_mw/train`
8. 已经基于这条训练实际执行过一次 render，命令等价于：

```bash
uv run python sources/new_arch/runs/251225/baseline_gamma999/config.py \
    mode=RENDER \
    wandb.enabled=false \
    checkpoint.path=/root/2512-mmarl/sources/new_arch/results/260630/1827/04-728-pettingzoo_mw/train/result/models
```

9. render 输出目录是：
   - `/root/2512-mmarl/sources/new_arch/results/260701/1457/31-353-pettingzoo_mw/render`
10. 这次 render 导出了 14 个视频；已经解释过这 14 个视频是 14 个独立 episode，不是同一段视频切片。
11. 用户看完 render 后的核心反馈是：
   - “不会摔，但是一个大跨步后停在那，不往前走。”

---

## 2. 当前这条 20M 训练到底是在什么环境里训练的

当前用户观察的这条训练，落地配置在：

- `/root/2512-mmarl/sources/new_arch/results/260630/1827/04-728-pettingzoo_mw/train/result/config.json`

从这个 `config.json` 可以确认：

### 2.1 训练环境

- `scenario = "default"`
- `terrain_config = [{"type": "terrain", "length": 600}]`
- `terrain_length = 600`
- `max_cycles = 500`
- `n_walkers = 3`

也就是说，这不是“纯平地原版 locomotion”配置，而是：

1. 使用 `gamma999` 这套自定义环境入口；
2. 场景是 `default`，不是 `raw`；
3. 通过 `terrain_config` 显式指定了整段 `terrain` 地形；
4. episode 长度只有 `500` 步。

### 2.2 算法配置

- `algo = MAPPO`
- `num_env_steps = 20_000_000`
- `n_rollout_threads = 8`
- `episode_length = 500`
- `gamma = 0.99`

这里有一个很重要的纠正：

- `gamma999` 这个模板源码默认写的是 `gamma=0.999`；
- 但用户这条已经跑完的 20M 训练，最终落地的 `config.json` 里实际是 `gamma=0.99`。

所以，不能只根据模板名判断最终训练参数，必须看结果目录里的 `config.json`。

### 2.3 终止与奖励相关参数

当前落地配置里还有几个特别关键的值：

- `forward_reward = 1.0`
- `fall_reward = -10.0`
- `terminate_on_fall = true`
- `terminate_reward = -100.0`
- `shared_reward = true`

这套组合意味着：一旦有 walker 摔倒，episode 非常容易被强惩罚终止。

---

## 3. 为什么视频里会出现“站住不摔，但不再前进”

目前最合理的解释是：策略学到了一个局部最优。

这个局部最优不是“高质量 locomotion”，而是：

1. 先做一个能快速稳定身体的大动作；
2. 之后尽量不要继续冒险；
3. 用“别摔倒”换取一个还过得去的总回报。

导致这种现象的主要原因，很可能是下面几项叠加：

### 3.1 跌倒终止惩罚过重

MultiWalker 默认配置里：

- `terminate_reward` 默认就是 `-100`
- `terminate_on_fall=True`

而用户这条训练正是按这组默认值落地的。

这会强烈鼓励策略把“不要死”排在“持续前进”之前。

### 3.2 `max_cycles=500` 太短

500 步对于“看出持续稳定前进”的行为来说偏短，尤其是在训练初期或中期，策略很容易学到：

- 活满 500 步就已经不错；
- 不需要为了更多前进距离去承担更大的失稳风险。

### 3.3 当前入口不是最适合练基础 locomotion 的入口

用户当前 20M 训练用的是 `gamma999` 路线。它的设计目标更像是：

- 自定义 `terrain` 地形；
- 自定义场景；
- 关注长期回报；

而不是“先在最简单的平地上把走路学扎实”。

### 3.4 不是原版 reward 路线

仓库里 `multiwalker_base_env` 默认还带有额外的角度奖励/惩罚逻辑。
历史上的 `mw_original_reward` 配置专门把这部分额外 reward 去掉了，只保留原版 PettingZoo MultiWalker 的基础 reward。

因此，从“学会稳定向前走”的角度看，`mw_original_reward` 这条线比当前这条 `gamma999` 更值得优先参考。

---

## 4. gamma 到底怎么参与运算

`gamma` 是折扣因子（discount factor）。

在 PPO / MAPPO 这种 on-policy 算法里，`gamma` 主要参与两类计算：

### 4.1 折扣回报

最直观的形式是：

```text
G_t = r_t + gamma * r_{t+1} + gamma^2 * r_{t+2} + ...
```

意思是：

- 当前奖励直接算 1 倍；
- 下一步奖励算 `gamma` 倍；
- 再下一步奖励算 `gamma^2` 倍；
- 越远的未来权重越小。

### 4.2 GAE 优势估计

HARL 里实际训练时还会用 GAE。代码对应的核心形式大致是：

```text
delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
gae_t = delta_t + gamma * lambda * gae_{t+1}
```

也就是说，`gamma` 不只是影响“return”，还会进入 advantage 的估计。

### 4.3 直觉解释

- `gamma` 小一些：更看重眼前
- `gamma` 大一些：更看重长期

在这个任务里：

- `gamma=0.99` 是比较标准的值；
- `gamma=0.999` 会更强调长期后果；
- 如果环境里“摔倒的长期代价”本来就很重，那么更大的 `gamma` 往往会进一步强化“保守存活”。

所以，`gamma` 会影响行为风格，但它不是当前“站住不动”问题的唯一主因。这个问题更像是：

- 强摔倒惩罚
- 偏短 episode
- 入口环境不够简单

三者叠加的结果。

---

## 5. 往期代码里，别人更像是怎么学会平稳走路的

这次对话里找到的最关键参考是：

- `sources/new_arch/runs/260116/mw_original_reward/mappo_baseline.py`
- `packages/MMARL_custom/mmarl_custom/customized_envs/mw_original_reward/exp_config.py`
- `packages/MMARL_custom/mmarl_custom/customized_envs/mw_original_reward/overrides/mw_original_reward_env.py`

这条历史路线的关键信息是：

1. 环境使用 `scenario="raw"`
2. `terrain_length = 600`
3. `max_cycles = 500`
4. `gamma = 0.99`
5. `num_env_steps = 40_000_000`
6. 奖励逻辑恢复为原版 PettingZoo MultiWalker reward

其中最关键的不是某一个参数单独多神奇，而是这个组合更适合基础 locomotion：

- `raw` 场景比当前 `default + terrain_config` 更接近原版；
- `gamma=0.99` 是标准值；
- `40M` 明显比当前 `20M` 更长；
- 去掉了自定义额外角度 reward，更贴近“让包裹持续前进”的原始目标。

换句话说，历史上更像“会正常走路”的路线，并不是靠把 `gamma` 调到很大，而更像是：

> 用原版 reward、相对简单的场景、足够长的训练步数，把最基本的 locomotion 先学出来。

---

## 6. 关于 max_cycles 的结论

用户已经明确提出：`max_cycles=500` 太小。

这次核对历史配置后，可以给出比较明确的判断：

- `500`：`gamma999`、`mw_original_reward`
- `1000`：`multiwalker_transient_baseline`、`multiwalker_transient`
- `1500`：部分 `slope_terrain`
- `2000`：一些双窗口扰动/连续任务配置

如果目标是：

> “训练一个能在平地上持续稳定走路的小人”

那么下一条训练更适合从 `1000` 起步，而不是继续用 `500`。

同时要注意：

- 不仅要改 `env_cfg.max_cycles`
- 也要把训练里的 `train.episode_length` 一起改成相同长度

否则环境长度和 rollout 长度会不一致。

---

## 7. 对下一条训练的明确建议

如果下一步目标是“先练出一个平地上稳定往前走的小人”，建议不要继续沿用当前这条 `gamma999` 路线。

更推荐的方向是：

### 7.1 优先思路

基于 `mw_original_reward` 或者一个新的平地 baseline，做一个专门的 runs 入口。

推荐设置：

- `scenario = raw`
- 不显式设置 `terrain_config`
- `max_cycles = 1000`
- `train.episode_length = 1000`
- `gamma = 0.99`
- `num_env_steps >= 20M`
- 更理想是 `40M`

### 7.2 如果想减轻“站住不动”

可以进一步参考 `transient_baseline` 的处理：

- 把 `terminate_reward` 从 `-100` 调轻到 `-10`

这样不会把“别摔”压得过重。

但这一点属于实验设计选择，需要单独记录为新的试验版本，不要和其他改动混在一起。

### 7.3 代码组织方式

如果要新开一条训练，建议：

- 在 `sources/new_arch/runs/` 下新建一个新的入口；
- 不要直接改掉已有历史入口；
- 把“平地稳走”的配置作为一条独立实验路线保存。

这样以后对比：

- 当前 `gamma999`
- 原版 reward baseline
- 平地 1000-step baseline

会清楚很多。

---

## 8. render / eval / checkpoint 使用时的几个提醒

### 8.1 mode 要用大写

应写：

```bash
mode=EVAL
mode=RENDER
mode=TRAIN
```

不要写小写 `eval`。

### 8.2 checkpoint 传的是 models 目录

例如：

```bash
checkpoint.path=/root/2512-mmarl/sources/new_arch/results/260630/1827/04-728-pettingzoo_mw/train/result/models
```

不要去双击模型文件；模型文件本身是二进制，本来就不能当普通文本看。

### 8.3 render 出 14 个视频不是异常

当前渲染配置里 `render_episodes=14`，所以会导出 14 个 episode 视频。

它们都使用同一套策略参数，但：

- 初始随机种子
- 初始状态细节
- episode 内部演化

都可能不同，所以视频不一样是正常现象。

---

## 9. 这次讨论之后，最值得记住的结论

一句话总结：

> 用户当前这条 20M 训练，不像是在“最简单的平地上学走路”，更像是在“带较重摔倒惩罚的自定义 terrain 环境里学会保守存活”，所以 render 才会出现“大跨步后站住不动”的现象。

因此，下一条更合理的实验方向应该是：

1. 回到更简单的基础 locomotion 设定；
2. 优先考虑 `raw + original reward`；
3. 把 `max_cycles` 和 `episode_length` 提到 `1000`；
4. 使用 `gamma=0.99`；
5. 如有需要，再单独测试更轻的终止惩罚。

