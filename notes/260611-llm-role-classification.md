# LLM 节点角色分类系统 —— 设计与实施记录

> **写作时间**：2026-06-11（**最后更新：2026-06-12**）
> **写作目的**：把一次完整的"从需求 → 探索 → 决策 → 落地"的对话过程
> 沉淀成可复现、可继承的设计文档。
> **目标读者**：以后会维护这套 LLM 角色系统的人（包括将来的自己）。

---

## 📌 更新日志

### 2026-06-12 重大变更

1. **"源头节点" 定义改变** 🆕
   - 旧：流量主要从此流入路网，对下游有显著扩散影响的入口型节点（**结构性判断**）
   - 新：**当前环境下第一个出现问题的节点**——所有出问题的节点中最早/最严重的那一个（**全局相对判断**）

2. **架构反转：per-agent 并行 → 单次批量调用**
   - 因为"第一个出问题的节点"必须**跨节点比较**，per-agent 路径做不到
   - 删除三个 manager 里的 `ThreadPoolExecutor`
   - 方法名 `execute_llm_per_agent` → `execute_llm_all_agents`
   - `core.py` 新增 `ask_roles_batch` + `RolesBatchAskResult`
   - HTTP 请求数：之前 N 次 → 现在 **1 次**（prompt 内含所有节点）

3. **三个 env 都 override `render()` 返回 None**
   - 解决 mw 的 pygame / mapdn 的 pyglet 在 headless 环境找不到 X display 的问题
   - sumo 已通过 `virtual_display` 解决，未动
   - LLM 角色分类**不需要可视化**，render 帧即使生成也没人接收

4. **三个环境真实跑通**
   - mapdn 第一次看到真实 LLM 输出：`{'agent_0': '稳定', 'agent_1': '风险', ...}`
   - 验证：LLM 能区分稳定 / 风险（mapdn 6 个 sgen 输出有差异）

---

## 0. 项目目标（一句话）

> **让 LLM 在 sumo / multiwalker / mapdn 三个环境中，给每个 agent（节点）
> 打一个四选一的"角色"标签：稳定节点 / 风险节点 / 恢复节点 / 源头节点。**

### 阶段划分

```
┌──────────────────────────────────────────────────────────────┐
│ 阶段 1：验证 LLM 判断能力（当前所在阶段）                       │
│   - 加载已训练 checkpoint，跑推理                              │
│   - 每 N 步**单次** LLM 调用，所有节点一起判断角色              │
│   - 评测 LLM 输出 vs ground truth 的匹配度                     │
│   - 角色"只存不用"，env.step() 行为不变                        │
├──────────────────────────────────────────────────────────────┤
│ 阶段 2：扰动注入 + 评测集设计（规划中）                          │
│   - 设计有代表性的扰动场景（lane_close / load_change ...）     │
│   - 标注 ground truth                                         │
│   - 批量运行 + 输出 CSV 对比                                    │
├──────────────────────────────────────────────────────────────┤
│ 阶段 3：角色 → 策略路由（远期）                                  │
│   - 离线训练多个策略 actor（按角色细分场景）                    │
│   - 运行时 LLM 输出角色 → 选对应 actor                          │
└──────────────────────────────────────────────────────────────┘
```

**关键约束**：
- **不参与训练**：LLM 调用只在执行/推理时触发，不进训练 loop（避免拖慢训练 + 引入梯度异常）
- **训练与执行解耦**：训练用裸 env（`PettingZooSumoEnv` 等），执行用带 LLM 的 env（`PettingZooSumoLLMEnv` 等）
- **三环境共享调用框架**：Role 枚举 / OpenAI client / ask_role 单点定义

---

## 1. 用户的详细需求（按对话提出的顺序）

| 顺序 | 需求点 | 出现节点 |
|---|---|---|
| 1 | 写一个独立文件，调 LLM 把 obs 转 prompt，输出"节点角色" | 最初设想（probe） |
| 2 | 受限分类：4 类标签（稳定 / 风险 / 恢复 / 源头） | 第二轮 |
| 3 | 三个环境（sumo / mw / mapdn）分别写 prompt | 第二轮 |
| 4 | 不参与训练，只参与执行 | 第四轮 |
| 5 | 复用已有的带 LLM 集成的环境（`*_llm_env.py`） | 第五轮 |
| 6 | 每个 agent 分别调 LLM，能并行最好 | 第六轮 |
| 7 | model 和 base_url 在脚本顶部显式可见（api_key 走环境变量） | 第八轮 |
| 8 | 扰动机制：可复刻 + 批量运行 + 对比 ground truth（评测用） | 第九轮 |
| 9 | 按 sumo 模式扩到 mw 和 mapdn | 第十轮 |
| 10 | 找一个"稳定运行但扰动下出一点问题"的环境做评测 | 第十一轮 |
| 11 | "源头节点" 重新定义为"第一个出问题的节点"；改为**单次批量调用** | 第十三轮 |
| 12 | mw / mapdn 在 headless 环境跑挂（pygame / pyglet 找不到 X display） | 第十四轮 |

---

## 2. 三层穿梭：决策过程的"为什么"

### 2.1 现象层 —— 用户看到的问题

```
"我想做一个调用 LLM 的操作，输入 obs，输出节点角色"
```

直接需求，但背后隐藏几个根本问题：
- 这个 LLM 调用是放训练里还是推理里？
- "节点角色"是开放式描述还是受限分类？
- 复用现有 LLM 集成代码 vs 另起炉灶？

### 2.2 本质层 —— 架构现状的真相

```
仓库分层（packages/ 里的 workspace 成员）：

   实验层     packages/MMARL_custom/    ← 具体实验
                      ↓
   框架层     packages/MMARL/           ← 新 hook 框架（Playbook/Metric/Event）
                      ↓
   算法层     packages/HARL/            ← 老 RL 算法封装
                      ↓
   基础层     packages/SUMO/  MAPDN/  COMMON_LOGGER/
```

**关键发现**（探索代码后才浮现）：

1. **LLM 集成是 HARL 老架构的"孤儿"**：
   - `packages/HARL/harl/envs/sumo_llm/` / `pettingzoo_mw_llm/` / `mapdn_llm/` 都有
   - 但 `grep sumo_llm sources/` 完全无匹配 → 新 MMARL 训练入口从未用过它们
   - **它们的壳子还在，可以直接复用**

2. **现有 LLM 调用模式（三个环境一摸一样）**：
   ```
   class XxxLLMEnv(XxxEnv, HarlEnvWithLLM):
       def step(actions):
           obs = super().step(actions)
           if cur_step % llm_frequency == 0:
               llm_manager.execute_llm(obs, state)
                   → _from_obs_to_prompt    # obs → prompt
                   → openai chat completion
                   → json.loads(response)
                   → _llm_decision_in_env   # 决策回写环境
   ```

3. **三个环境 LLM 之前在做什么**：
   - **sumo**：输出 `{"skillset": "lane_close"}` → 切换预设信号方案
   - **mapdn**：输出 `{"skillset": "emergency_max"}` → 强制所有动作为最大
   - **mw**：输出 `{"target_vs": [...]}` → 直接改 walker 目标速度
   - 全部是**闭环控制器**，不是探针

4. **扰动机制有两套，互不通**：
   ```
   老 HARL events  →  SumoEnvConfig.events = [Event(...)]
                     ↓ 只 lane_close 一种
                     ↓ 我们当前 *_llm_env 用的这套
   
   新 MMARL playbook  →  SumoEnvConfig.playbook_specs = [PlaybookSpec(...)]
                        ↓ lane_close + traffic_surge + continuous_surge
                        ↓ sumo_visual_diagnostics 用的这套
                        ↓ 但只能挂 MMARLSumoEnv（我们用不了）
   ```

5. **mmarl_models/ 里有大量 checkpoint**（我最初搜 checkpoints.md 误判为"没有 sumo checkpoint"）：
   - sumo: `sumo_baseline_raw`, `sumo_variant_3x3_baseline`, `sumo_curriculum_*` ...
   - mw: `mw_old_happo_best`（3 walker happo）, `mw_mappo_0119_scale_n*`（N walker mappo）
   - mapdn: `mapdn_baseline_raw`, `mapdn_transient_*`, `mapdn_curriculum_*` ...

### 2.3 哲学层 —— Linus 风格的几个判断

#### 判断 1：复用 `*_llm_env.py` 是"短平快" + "受限"

**好处**：
- 现成壳子，1 个 manager + 1 个 env 文件改造完成
- HARL env factory 已注册（`"sumo_llm"`, `"mapdn_llm"`, `"pettingzoo_mw_llm"`）
- 可以走 HARL Runner 直接 render，零新建 Entrypoint

**代价**：
- 只能用老 HARL events 扰动（只有 lane_close 一种）
- 失去新 MMARL Playbook / Metric / 快照系统

**结论**：按 Linus 第二条「先写能跑的最简实现」，**走这条路**。架构债以后再还。

#### 判断 2：探针 ≠ 控制器，不要硬继承

```
现有 LLMManager 抽象：
  - 强制实现 _from_obs_to_prompt 和 _llm_decision_in_env（闭环决策）
  - 强耦合 parent_env / env / real_env 三层指针
  - 设计语义是"控制器"

我们要的：
  - 输出角色标签
  - 不回写环境
  - 设计语义是"探针 + 旁观者"
```

**结论**：保留继承（满足抽象方法），但 `_from_obs_to_prompt` 改为 `raise NotImplementedError`，`_llm_decision_in_env` 改为 no-op。**主路径换成新方法** `execute_llm_all_agents`（2026-06-12 由 `execute_llm_per_agent` 改名）。

#### 判断 3：反向依赖是架构红线

**最初考虑**：Role 枚举 + ask_role 放 `packages/MMARL/mmarl/framework/tools/`。

**架构事实**（用 `grep "^from mmarl" packages/HARL/` 验证）：
```
现状：MMARL → HARL（单向，下游依赖上游）
若放 MMARL：HARL/sumo_llm/llm/sumo_llm_manager.py 要 import mmarl
            → 形成 HARL → MMARL 反向依赖
            → 从"零反向"破到"开口子"，下次更难拒绝
            → Linus 第三条坏味道：循环依赖前兆
```

**最终位置**：`packages/HARL/harl/common/llm_role/`
- 与 `*_llm_manager.py` 同包，零反向依赖
- 未来 MMARL 想用？正向 import 即可（MMARL 本就依赖 HARL）

#### 判断 4：调用粒度 —— 先选 per-agent 并行，后改为单次批量

**两种设计**：
```
方案 A（一次问完所有 agent）：
  1 次 LLM 调用，prompt 包含所有 16 个节点的状态
  → 输出 {"roles": {"A0": "...", "A1": "..."}}
  → 1 次调用，token 量大

方案 B（每 agent 一次并行）：
  16 次 LLM 调用，每次只关心一个节点
  → 每次输出 {"role": "..."}
  → ThreadPoolExecutor 并行，整批耗时 ≈ 最慢一次
```

**初次决定（2026-06-11）：用户选 B**。理由：
- prompt 更短、聚焦
- 错误隔离（单个 agent 失败不影响其它）
- 更接近"分类器"的本质（一次只判一个对象）

**实现**：`ThreadPoolExecutor(max_workers=n_agents)`，OpenAI client 线程安全可复用。

**反转（2026-06-12）：改回方案 A**。触发原因：
- "源头节点"重新定义为"**当前环境下第一个出现问题的节点**"
- 这是个**全局相对判断**——LLM 必须同时看到所有节点状态才能选"最先 / 最严重"
- per-agent 路径每次只看一个节点，**根本判不了**"相对"

**新实现**：
- `core.py` 新增 `ask_roles_batch(prompt, agent_ids) → RolesBatchAskResult`
- 三个 manager 删除 ThreadPoolExecutor + `__del__`
- prompt 模板从"单节点 block" 重构为 "header + 多节点 block 循环 + footer"
- 失败兜底：LLM 输出 JSON 漏 key → 自动补 `Role.STABLE` + stderr warn
- HTTP 请求数：N → **1**

**教训**：设计取舍是动态的，**需求变了架构就要变**。"每节点并行"和"一次批量"没有绝对优劣，**取决于角色定义需不需要全局视角**。

#### 判断 5：完全替换 skillset，不要并存

```
A. 完全替换：prompt 只问 roles，旧的 skillset 决策路径删除
B. 两者并存：prompt 同时输出 roles + skillset，保留旧能力
```

**用户的远期计划**："训练多个策略 → LLM 看 role → 选执行哪个策略"，**用不到 skillset 那条路**。

**结论**：完全替换。dead code 立刻删（Linus 第二条坏味道：冗余）。

#### 判断 6：API key 不放代码，model/base_url 显式可见

```
api_key       → 敏感凭据 → 必须环境变量 / .env（避免 git 泄漏）
model         → 公开信息 → 脚本顶部常量，方便切换
base_url      → 公开信息 → 同上
```

发现 ARCHIVED/skill/0.run/ablations/2.various_llm_base/run.sh 里上个人留过 3 个 api_key（已废弃），是反面教材——证明这条规则的必要性。

#### 判断 7：扰动 —— 不要为了优雅过早重构

讨论过三个走法：
- **走法 1**（3 小时）：架构治理 = inject 下沉 SUMO + traffic_surge 搬 HARL
- **走法 2**（1-1.5 天）：完整重构，LLM hook 移到 MMARLSumoEnv
- **方案 A**（10 分钟）：直接在 env.step() 里硬塞 5-10 行 traci 调用

**用户最终决定**：当前阶段先**跳过扰动**，专心扩展到 mw / mapdn + 调 prompt。扰动等 prompt 验证后再说。

理由：t=0 obs 全 0 时 LLM 判断"角色"是瞎猜，但 sumo 默认车流自然演化也能产生节点拓扑差异（边缘 vs 中心），先看这部分输出。

#### 判断 8："抽 base 类"等三个实例都做完再说

```
sumo（1 个实例）→ 不抽，怕过度设计
+ mw + mapdn（共 3 个实例）→ 看代码 80% 重复才抽
```

按 Linus「先写能跑的」，**先 ctrl-c ctrl-v 三遍**，重复模式自己浮现后再抽。当前**未抽 base 类**，三个 manager 各自独立。

---

## 3. 最终实施清单

### 3.1 新增文件

```
packages/HARL/harl/common/llm_role/
├── __init__.py                 # 暴露 Role / ask_role / ask_roles_batch / LLMConfig
└── core.py                     # Role 枚举 + LLMConfig
                                # ask_role(单次单角色)        → RoleAskResult
                                # ask_roles_batch(单次多角色) → RolesBatchAskResult ★主路径

scripts/
├── sumo_llm_role_rollout.py    # SUMO 执行入口（加载 checkpoint + rollout + 调 LLM）
├── mw_llm_role_rollout.py      # MultiWalker 执行入口
└── mapdn_llm_role_rollout.py   # MAPDN 执行入口
```

### 3.2 改造文件（最新状态 2026-06-12）

| 文件 | 改造内容 |
|---|---|
| `packages/HARL/harl/envs/sumo_llm/llm/sumo_llm_manager.py` | `SumoNodeSnapshot` dataclass + `_PROMPT_HEADER` + `_NODE_BLOCK_TEMPLATE` + `_PROMPT_FOOTER` 三段；`execute_llm_all_agents` 单次批量调用；**已删 ThreadPoolExecutor** |
| `packages/HARL/harl/envs/sumo_llm/pettingzoo_sumo_llm_env.py` | 加 `cur_roles: dict[str, Role]` 字段；删除 `should_use_predefined_signal_phases` / `traffic_info` dead code；step() 内调 `execute_llm_all_agents` |
| `packages/HARL/harl/envs/pettingzoo_mw_llm/llm/manager.py` | 同 sumo：`MWWalkerSnapshot` + 多 walker 合并 prompt + 单次调用 |
| `packages/HARL/harl/envs/pettingzoo_mw_llm/pettingzoo_mw_llm_env.py` | 加 `cur_roles`；**override `render()` 返回 None**（避开 pygame X display）；删 `target_vs` dead code |
| `packages/HARL/harl/envs/mapdn_llm/mapdn_llm_manager.py` | 同 sumo：`MapdnRegionSnapshot` + 多 region 合并 prompt + 单次调用 |
| `packages/HARL/harl/envs/mapdn_llm/mapdn_llm_env.py` | 加 `cur_roles`；**override `render()` 返回 None**（避开 pyglet X display）；删 `should_use_max_action` dead code |

### 3.3 修复文件（顺手）

| 文件 | 修复 |
|---|---|
| `packages/HARL/harl/envs/pettingzoo_mw/pettingzoo_mw_env.py:219` | 删除一个 `≠`（U+2260）字符——`Initial commit` 起就一直在的 SyntaxError，因为之前没人 import 过 mw_llm 链路所以没暴露 |

### 3.4 删除文件

`sources/new_arch/tools/llm_role_probe/` 整个目录（最初探索时写错位置的 probe，已废弃）。

---

## 4. 三个环境的对照表

| 维度 | SUMO | MultiWalker | MAPDN |
|---|---|---|---|
| Env 类 | `PettingZooSumoLLMEnv` | `PettingZooMWLLMEnv` | `MapdnLLMEnv` |
| HARL factory key | `"sumo_llm"` | `"pettingzoo_mw_llm"` | `"mapdn_llm"` |
| "节点"含义 | 交通信号路口 | walker (双足机器人) | 电力子区域（sgen） |
| 推荐 checkpoint | `sumo_baseline_raw`（4×4）<br>`sumo_variant_3x3_baseline`（3×3） | `mw_old_happo_best`（3 walker, happo）<br>`mw_mappo_0119_scale_n5_baseline`（5 walker, mappo） | `mapdn_transient_1m_mappo_baseline`（见过扰动） |
| 默认 agent 数 | 16 (grid4x4) / 9 (grid3x3) | 3 / N（看 checkpoint） | 6 (case33) |
| Snapshot dataclass | `SumoNodeSnapshot` | `MWWalkerSnapshot` | `MapdnRegionSnapshot` |
| 关键 obs 字段 | 入向/出向车道、密度、排队、信号相位 | hull_angle、target_v、target_h、包裹偏移 | 完整 obs（含 vm_pu / 负荷 / PV） |
| llm_frequency | 40 | 50 | 20 |
| Prompt 模板位置 | `sumo_llm_manager.py:_PROMPT_HEADER` | `pettingzoo_mw_llm/llm/manager.py:_PROMPT_HEADER` | `mapdn_llm_manager.py:_PROMPT_HEADER` |
| Render 行为 | rgb_array + virtual_display | **override 返回 None** | **override 返回 None** |

---

## 5. 关键设计模式（三个环境共享）

### 5.1 Manager 的统一结构（2026-06-12 单次批量版）

```python
@final
class XxxLLMManager(LLMManager[...]):
    parent_env: "XxxLLMEnv"

    def __init__(self, parent_env, env, real_env, llm_config):
        super().__init__(parent_env, env, real_env, llm_config)
        # 无线程池 —— 单次调用，N 个 agent 合并在一个 prompt 里

    def execute_llm_all_agents(self, obses, state) -> dict[str, Role]:
        agents = list(self.parent_env.agents)
        snapshots = {a: self._snapshot(...) for a, obs in zip(agents, obses)}
        prompt = _build_batch_prompt(snapshots)  # 头 + 多节点 block + 尾
        result = ask_roles_batch(client, cfg, prompt, agents)  # ★ 单次 LLM 调用
        self.token_usage = result.tokens
        self.time_usage = result.time_sec
        self.parent_env.cur_roles = result.roles                # 回写 env.cur_roles
        return result.roles

    # 旧抽象方法：保留以满足基类
    def _from_obs_to_prompt(self, obses, state):
        raise NotImplementedError("已弃用：用 execute_llm_all_agents")
    def _llm_decision_in_env(self, decisions):
        return None  # no-op
```

**Prompt 模板的三段结构**（关键设计）：
```
_PROMPT_HEADER       # 任务说明 + 4 类角色定义（含新的"源头节点"语义）
_XXX_BLOCK_TEMPLATE  # 单节点字段；外层循环 N 个节点拼一起
_PROMPT_FOOTER       # 判别要点：先找问题节点 → 选"最先/最严重" → 其它分类
```

### 5.2 Env 的统一结构

```python
class XxxLLMEnv(XxxEnv, HarlEnvWithLLM):
    cur_roles: dict[str, Role]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.llm_manager = self._init_llm_manager()
        self.llm_frequency = N
        self.cur_roles = {}

    def render(self):
        return None  # ★ 禁用渲染（mw 的 pygame / mapdn 的 pyglet 需要 X display）

    def step(self, actions):
        obs, ... = super().step(actions)  # 行为同基类

        if self.cur_step % self.llm_frequency == 0:
            self.llm_manager.execute_llm_all_agents(obs, state[0])
            # ↑ 内部单次 LLM 调用，回写 self.cur_roles

        # 写 info：方便下游消费
        for agent in agents:
            info[agent]['llm_role'] = self.cur_roles.get(agent, ...).value
            info[agent]['llm_token_usage'] = ...
            info[agent]['llm_time_usage'] = ...

        return obs, ...
```

### 5.3 Rollout 脚本的统一结构

```python
# 1) parse CLI（checkpoint, episodes, llm_model, llm_base_url 等）
# 2) 读 checkpoint 的 config.json
# 3) ⚡ 关键 swap：args["env"] = "sumo_llm" / "pettingzoo_mw_llm" / "mapdn_llm"
# 4) algo_args 设 render 模式 + model_dir
# 5) RUNNER_REGISTRY[algo](args, algo_args, env_args)
# 6) runner.restore() → runner.render() → runner.close()
```

---

## 6. 还没做的事 / 已知限制

### 6.1 prompt 待调

三个 prompt 都是**第一版骨架**，需要根据实际 LLM 输出迭代：
- 是否需要更多 obs 字段语义化（例如 mapdn 现在只给 raw_obs，没单独抽 vm_pu）
- 4 类角色定义是否清晰
- 判别提示是否引导得当

### 6.2 扰动未接入

当前三个脚本默认**无外部扰动**：
- sumo：grid 自然车流（PV 时序）
- mw：默认地形
- mapdn：`disturbances=[]`（VoltageControl 数据驱动 PV 变化但无事件扰动）

如果要加扰动，三个走法（按代价排序）：
- 硬塞 5 行 traci 调用到 env.step()（最快）
- 参数化扰动 + CLI（评测严肃用途，1.5-2 小时）
- 走法 1 重构（架构正，3 小时）

### 6.3 评测脚手架未写

需要：
- 扰动场景配置文件（JSON / YAML）
- 批量运行（bash for 循环 + 不同 seed）
- CSV 输出（step, agent, role, ground_truth）
- 精度统计脚本

### 6.4 mw 的 obs 索引可能要调

`MWWalkerSnapshot` 里 `hull_angle = obs[0]`、`package_x_offset = obs[-3]` 是按 `mw_move.py` 的字段顺序简化定位，实际 obs 布局如果不一致需要调整 `_snapshot_walker()` 里的索引。

### 6.5 mapdn snapshot 只给 raw_obs

LLM 要靠原始数字判电压越限。可以未来在 snapshot 里加 "电压字段定位 helper"（按训练时的 state_space 配置切片）。

### 6.6 "源头节点"判定的潜在歧义

新定义"**第一个出问题的节点**"在 prompt 里写得清楚，但有两个判定语义：
- **时间维度**：当前 step 之前最早出问题（需要 LLM 记忆历史，单次调用没法做）
- **严重度维度**：当前 step 偏离最严重的那个

实际 prompt footer 里采用 **"最先 / 最严重"** 并列表述，让 LLM 自行权衡。
如果发现 LLM 总把所有"问题节点"都标"风险"而**从不**输出"源头"，可能需要：
- 在 prompt 里更强调"必选一个最突出的当源头"
- 或者在 manager 里加后处理：风险节点中 vm_pu 偏离最远的强制标"源头"

### 6.7 render 被 override 为 None 的副作用

mw 和 mapdn 的 `render()` 现在返回 None。未来如果想：
- 生成可视化视频（dataset / paper figure）
- 实时观察 walker 跌倒 / 电压波形

需要**单独写**保存帧的逻辑（参考 sumo_visual_diagnostics 的 collector hook），不能直接复用 Runner.render() 的内置可视化能力。

---

## 7. 运行命令（速查）

### 前置

```bash
source /root/2512-mmarl/.venv/bin/activate
export OPENAI_API_KEY=sk-xxx           # 必须
# 脚本顶部 DEFAULT_LLM_MODEL / DEFAULT_LLM_BASE_URL 可改
```

### SUMO

```bash
# 4×4 baseline (1M steps)
python scripts/sumo/sumo_llm_role_rollout.py \
    --checkpoint /root/2512-mmarl/mmarl_models/sumo_baseline_raw \
    --episodes 1 --num-seconds 2000

# 3×3 baseline (2M steps, 9 节点)
python scripts/sumo/sumo_llm_role_rollout.py \
    --checkpoint /root/2512-mmarl/mmarl_models/sumo_variant_3x3_baseline \
    --episodes 1 --num-seconds 2000
```

### MultiWalker

```bash
# 3 walker happo baseline
python scripts/mw/mw_llm_role_rollout.py \
    --checkpoint /root/2512-mmarl/mmarl_models/mw_old_happo_best \
    --algo happo --episodes 1

# 5 walker mappo（share_param=True，可改 walker 数但不推荐）
python scripts/mw/mw_llm_role_rollout.py \
    --checkpoint /root/2512-mmarl/mmarl_models/mw_mappo_0119_scale_n5_baseline \
    --episodes 1
```

### MAPDN

```bash
# case33 transient（推荐做评测：训过扰动）
python scripts/mapdn/mapdn_llm_role_rollout.py \
    --checkpoint /root/2512-mmarl/mmarl_models/mapdn_transient_1m_mappo_baseline \
    --episodes 1
```

---

## 8. 哲学小结

> **"复杂性是最大的敌人"** —— Linus

这个项目最重要的一次设计判断不是"加了什么"，而是"**没加什么**"：
- 没把 LLM hook 提到 mixin（等三个实例都做完再抽）
- 没复用 MMARL 的 PlaybookSpec（架构不通，硬接就是反向依赖）
- 没在第一版加扰动（先验证 prompt，扰动是后续工作）
- 没建评测脚手架（先看一次输出，再决定要什么）

每一次"不做"都换来了更小的代码量、更短的调试时间、更清晰的边界。

下次新增能力时，问的不应该是「该怎么扩」，而是「**这个能力到底要不要现在加**」。

### 2026-06-12 补充：架构反转的教训

这个项目第二个重要的教训是**设计取舍会变**：
- 一开始所有论据都支持"per-agent 并行"（prompt 聚焦、失败隔离、便宜模型容易消化）
- 但需求一改（源头节点 = 全局相对判断），所有论据集体作废
- **必须从"per-agent 并行"翻盘到"单次批量"**

如果当时为了"复用"硬抽了 base 类、强制所有 manager 走 per-agent 路径，
这次重构就要拆 base 类、动 3 倍代码。**幸亏当时没抽**——Linus 第二条
「先写能跑的」+「重复 3 次再抽」的克制，无意中救了一次。

---

## 附录 A：踩过的坑

| 坑 | 现象 | 修复 |
|---|---|---|
| `self.env.n_agents` | `aec_to_parallel_wrapper` 没有 `n_agents` 属性 | 改 `self.parent_env.n_agents` |
| `self.real_env.traffic_signals` | `SumoEnvironmentPZWithGlobalState` 下面还有一层 `.env` | 改 `self.real_env.env.traffic_signals` |
| `pettingzoo_mw_env.py:219` 的 `≠` | `Initial commit` 起的 SyntaxError，平时不暴露因为没人 import mw_llm 链路 | 删字符 |
| `inject_vehicle_batch` 在 MMARL | 想从 HARL 复用形成反向依赖 | 暂未解决（决定先不加扰动） |
| `checkpoints.md` 误导 | 我误以为没有 sumo checkpoint，其实在 `mmarl_models/` | 教训：搜全仓库再下结论 |
| **mw 跑 render 时 pygame 没 X display**（2026-06-12） | `pygame.error: No available video device` | `MapdnLLMEnv` / `PettingZooMWLLMEnv` 都 override `render()` 返回 None |
| **mapdn 跑 render 时 pyglet 没 X display**（2026-06-12） | `pyglet.display.xlib.NoSuchDisplayException: Cannot connect to "None"` | 同上 |
| **"批量" 一词引起误解**（2026-06-12） | 我说 `ask_roles_batch` 用户以为是"批处理多次调用" | 改用 "**单次** API 调用，输出包含所有 agent 的 JSON" 这样的表述 |

## 附录 B：依赖关系最终图

```
                      packages/
                          │
   ┌──────────────────────┼───────────────────────────┐
   │                      │                            │
   ▼                      ▼                            ▼
SUMO/              HARL/                            MMARL/
sumo_rl            common/llm_role/  ← 新增          framework/...
                   envs/sumo/
                   envs/sumo_llm/   ← 改造
                   envs/pettingzoo_mw_llm/  ← 改造
                   envs/mapdn_llm/   ← 改造
                          │
                          ▼
                   scripts/
                   sumo_llm_role_rollout.py     ← 新增
                   mw_llm_role_rollout.py       ← 新增
                   mapdn_llm_role_rollout.py    ← 新增
```

依赖方向：SUMO/MAPDN 等基础 → HARL → MMARL → 实验。**未引入任何反向依赖**。

---

## 附录 C：调用链 / 输出格式（2026-06-12 单次批量版）

### Manager → core.py → OpenAI 的调用链

```
env.step()
    │
    ▼ 每 N 步触发
manager.execute_llm_all_agents(obses, state)
    │
    ▼ 构造 snapshots dict
manager._snapshot_xxx(agent_id, obs) → XxxSnapshot dataclass × N
    │
    ▼ 拼 prompt
_build_batch_prompt(snapshots)
    = _PROMPT_HEADER + N × _XXX_BLOCK_TEMPLATE + _PROMPT_FOOTER
    │
    ▼ 单次 HTTP 请求
ask_roles_batch(client, cfg, prompt, agent_ids)
    │
    ▼
openai.chat.completions.create(model, messages=[{role: user, content: prompt}])
    │
    ▼
RolesBatchAskResult(roles={agent_id: Role}, tokens, time_sec)
    │
    ▼ 回写
env.cur_roles = result.roles
info[agent]['llm_role' / 'llm_token_usage' / 'llm_time_usage'] = ...
```

### LLM 输出 JSON 格式（强制约定）

`_build_batch_instruction()` 会在 prompt 末尾追加严格输出指令：

```json
{
  "roles": {
    "agent_0": "稳定节点",
    "agent_1": "风险节点",
    "agent_2": "源头节点",
    ...
  }
}
```

兜底：
- LLM 漏 key 或标签错 → 该 agent 自动标 `Role.STABLE`，stderr 打 WARN
- LLM 返回 markdown 包裹（```json ... ```）→ `ask_roles_batch` 自动从原文抠 `{...}` 块
- LLM 整批挂掉 → manager 把 `cur_roles` 设为空 dict + 打 BATCH FAIL，env 继续运行
