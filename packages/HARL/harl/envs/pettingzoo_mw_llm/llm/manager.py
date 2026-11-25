"""
================================================================
PettingZooMWLLMManager —— MultiWalker 节点角色 LLM 调用器（单次批量版）
================================================================
职责：
- 每次触发时，把所有 walker 的状态汇总成一条 prompt，**单次** LLM 调用
- LLM 输出 {agent_id: Role} dict（当前 MultiWalker 使用三选一：无关紧要/支撑/问题）
- 结果回填到 parent_env.cur_roles，env 自己决定怎么用（当前阶段：只存）

设计变迁：
- 最早：单次调用输出 {"target_vs": [...]} 直接控制 walker 目标速度
- 之后：per-walker 并行调用，每个 walker 独立判角色
- 再后：单次调用，仅按 raw_obs 抽几个字段进 prompt
- 现在：**单次调用 + 四段式 prompt**
        [1] HEADER       —— 任务/环境/角色定义
        [2] TOPOLOGY     —— 全局地形 + walker 空间布局 + 邻居间距
        [3] DYNAMICS     —— 每个 walker 的姿态/速度/控制
        [4] FOOTER       —— 判别要点
  ↑ 拓扑信息直接从 real_env.walkers[i].hull / real_env.terrain_x/y 抽，
    不再让 LLM 在 raw_obs 数字里猜哪几位是地形。
================================================================
"""

from __future__ import annotations

import bisect
import os
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional, Union, final

import numpy as np

from harl.common.llm_role import (
    LLMConfig as RoleLLMConfig,
    MW_THREE_ROLE_SET,
    Role,
    ask_roles_batch,
)
from harl.envs.harl_env_llm import LLMConfig, LLMManager
from harl.envs.pettingzoo_mw_llm.inspect import dump_inspection
from harl.envs.pettingzoo_mw.pettingzoo_mw_env import (
    ObsType,
    StateType,
    TEnv,
    TEnvRaw,
)

if TYPE_CHECKING:
    from ..pettingzoo_mw_llm_env import PettingZooMWLLMEnv


# ════════════════════════════════════════════════════════════════
# Snapshot dataclasses：把"角色判断要看的所有东西"装齐
# ════════════════════════════════════════════════════════════════
@dataclass
class TerrainSummary:
    """全 episode 固定的地形摘要（reset 后重算一次即可，但每次拼也便宜）。"""

    total_length: float    # 地形总长度（Box2D 仿真坐标单位）
    max_height: float
    min_height: float
    height_range: float    # max - min
    hardcore: bool         # 是否含 STUMP/PIT/STAIRS 等障碍


@dataclass
class WalkerTopology:
    """单 walker 的空间布局、地形特征、与包裹的支撑关系。"""

    pos_x: float           # hull.position.x
    pos_y: float           # hull.position.y
    ground_y: float        # 脚下地面高度
    local_slope: float     # 脚下 ±1 步差分（>0 上坡）
    slope_ahead: float     # 向右 5 步斜率
    bumpiness: float       # 周围 ±3 步高度极差
    dist_to_left: float    # 与左邻居 x 距离（nan = 无左邻居；只看"过近碰撞"风险）
    dist_to_right: float   # 与右邻居 x 距离（同上）
    # ── walker 与共享包裹的支撑关系 ──
    pkg_offset_x: float    # walker_x - pkg.x，正=walker 在包裹中心右侧
    pkg_left_margin: float # walker_x - pkg_left_edge，>0=walker 在包裹下方安全；<0=已脱出左端
    pkg_right_margin: float# pkg_right_edge - walker_x，>0=walker 在包裹下方安全；<0=已脱出右端
    support_coverage: float# walker hull 与包裹底面的水平重合率，0~1
                           # 1.0=完全被覆盖；0.5=只盖半个头；0=完全脱出（≈"杆子掉了"）


@dataclass
class WalkerDynamics:
    """单 walker 的动态量（姿态/速度/控制目标）。"""

    hull_angle: float      # 身体倾斜角度（弧度）
    vel_x: float
    vel_y: float
    is_fallen: bool
    target_v: float        # 仅 move 场景由 BipedalWalker_move 注入
    target_h: float


@dataclass
class PackageState:
    """共享包裹的位置、倾角与长度（episode 固定）。"""

    pos_x: float
    pos_y: float
    angle: float           # 弧度
    length: float          # 包裹长度（Box2D 单位）；用于算 walker 支撑覆盖率


# ────────────────────────────────────────────────────────────────
# 几何常量（来自 multiwalker_base.py）
# ────────────────────────────────────────────────────────────────
# HULL_POLY = [(-30, +9), (+6, +9), (+34, +1), (+34, -8), (-30, -8)]
# 单位：raw SCALE 单位；除以 SCALE=30 转 Box2D 单位
_HULL_X_MIN = -30.0 / 30.0   # ≈ -1.0
_HULL_X_MAX = +34.0 / 30.0   # ≈ +1.133
_HULL_WIDTH = _HULL_X_MAX - _HULL_X_MIN  # ≈ 2.133


# ────────────────────────────────────────────────────────────────
# Severity & 时态参数
# ────────────────────────────────────────────────────────────────
_HISTORY_LEN = 5              # 每 walker 保留最近 5 次 severity
_PROBLEM_THRESHOLD = 0.45     # severity > 0.3 视为"出问题"
_TREND_NOISE_BAND = 0.05      # 严重度变化 < 此值视为"无明显变化"


def _compute_severity(snap: MWWalkerSnapshot) -> float:
    """单 walker 当前严重度（0~∞，0=完全没事，1=已达阈值，>1=超阈值）。

    取多个维度的最大值——最糟的那个决定整体。
    摔倒不计入：不可恢复，单独由 is_fallen 字段表达。
    """
    t = snap.topology
    d = snap.dynamics
    return max(
        1.0 - t.support_coverage,     # 包裹脱出程度
        abs(d.hull_angle) / 0.3,      # 倾角越界程度
    )


def _first_cross_calls_ago(trail: list[float]) -> Optional[int]:
    """窗内"首次超阈值"距今几次调用。

    返回值：
        None  —— 整个窗口都没超过阈值
        0     —— 仅当前这次超过（最新）
        k>0   —— k 次调用之前首次超过（越大=越早开始有问题）
    """
    for i, s in enumerate(trail):
        if s > _PROBLEM_THRESHOLD:
            return len(trail) - 1 - i  # 与窗口最后一个（当前）的距离
    return None


def _describe_trend(trail: list[float]) -> str:
    """根据严重度尾序列给一个简短趋势标签。

    - 全部 ≤ 阈值 → "持续平稳"
    - 全部 > 阈值 → "持续异常"
    - 最近在降 → "改善中"
    - 最近在升 → "恶化中"
    - 其他 → "波动"
    """
    if not trail:
        return "无数据"
    if max(trail) <= _PROBLEM_THRESHOLD:
        return "持续平稳"
    if min(trail) > _PROBLEM_THRESHOLD:
        return "持续异常"
    if len(trail) < 2:
        return "新出现"
    diff = trail[-1] - trail[0]
    if diff < -_TREND_NOISE_BAND:
        return "改善中"
    if diff > _TREND_NOISE_BAND:
        return "恶化中"
    return "波动"


@dataclass
class WalkerHistory:
    """单 walker 的时态摘要（manager 维护，每次 LLM 调用刷新一次）。

    设计：**纯滑动窗口语义**——只看最近 K 次，不维护跨 episode 的永久标记。
    所有派生字段都从 severity_trail 算出来，状态机可逆（恢复→稳定）。
    """

    severity_trail: list[float]            # 最近 K 次 severity（含当前）
    trend: str                              # "改善中" / "恶化中" / "持续平稳" / "持续异常" / "波动"
    currently_problematic: bool             # 当前 severity > 阈值
    had_problem_in_window: bool             # 窗内任一 severity > 阈值
    first_crossed_calls_ago: Optional[int]  # 窗内首次超阈值距今几次（None=窗内没事）
                                            # 越大=越早超过=越可能是源头


@dataclass
class MWWalkerSnapshot:
    """单 walker 的完整快照（=身份 + 拓扑 + 动态 + 时态 + raw_obs 兜底）。"""

    walker_id: str
    walker_idx: int
    n_walkers: int
    topology: WalkerTopology
    dynamics: WalkerDynamics
    history: Optional[WalkerHistory] = None  # 首次调用时为 None
    raw_obs: list[float] = field(default_factory=list)


# ════════════════════════════════════════════════════════════════
# 地形特征提取：从 terrain_x/y 抽 walker 局部信息
# ════════════════════════════════════════════════════════════════
def _terrain_around(real_env: Any, walker_x: float) -> dict:
    """以 walker 为圆心，查它脚下/前方/周围的地形特征。"""
    tx, ty = real_env.terrain_x, real_env.terrain_y
    n = len(tx)
    if n < 3:  # 退化兜底
        return {"ground_y": 0.0, "local_slope": 0.0, "slope_ahead": 0.0, "bumpiness": 0.0}

    i = bisect.bisect_left(tx, walker_x)
    i = max(1, min(i, n - 2))  # 边界保护：i±1 / i+5 都安全

    ground_y = float(ty[i])
    local_slope = float((ty[i + 1] - ty[i - 1]) / max(tx[i + 1] - tx[i - 1], 1e-6))

    j = min(i + 5, n - 1)  # walker 朝右走，取前方 5 步
    slope_ahead = float((ty[j] - ty[i]) / max(tx[j] - tx[i], 1e-6))

    lo, hi = max(0, i - 3), min(n, i + 4)
    window = ty[lo:hi]
    bumpiness = float(max(window) - min(window))

    return {
        "ground_y": ground_y,
        "local_slope": local_slope,
        "slope_ahead": slope_ahead,
        "bumpiness": bumpiness,
    }


def _build_terrain_summary(real_env: Any) -> TerrainSummary:
    tx, ty = real_env.terrain_x, real_env.terrain_y
    if not tx or not ty:
        return TerrainSummary(0.0, 0.0, 0.0, 0.0, False)
    return TerrainSummary(
        total_length=float(tx[-1] - tx[0]),
        max_height=float(max(ty)),
        min_height=float(min(ty)),
        height_range=float(max(ty) - min(ty)),
        hardcore=bool(getattr(real_env, "hardcore", False)),
    )


# ════════════════════════════════════════════════════════════════
# Prompt 模板：四段式
#   [1] HEADER     任务说明 + 环境说明 + 4 类角色定义
#   [2] TOPOLOGY   全局地形 + walker 空间布局表 + 邻居间距 + 包裹
#   [3] DYNAMICS   每 walker 一段动态状态
#   [4] FOOTER     判别要点
# ════════════════════════════════════════════════════════════════
# Legacy 旧四类 prompt（保留备查，先不删除）
# _PROMPT_HEADER = """
# 你是一位「多智能体协作搬运」任务的资深分析师。下面是环境与任务的核心说明，
# 随后给出当前时刻所有 walker（双足机器人）的状态快照。请综合判断后，
# 为每一个 walker 选一个角色（四选一）。
#
# ────────────────────────────────────────
# ## 环境与任务说明（MultiWalker，PettingZoo SISL）
#
# MultiWalker 是多智能体协作环境：**N 个双足机器人**共同支撑一根长条包裹
# （package），在地形上向右移动。
#
# - 机器人数量: 当前 N = {n_walkers}（可配置 2~10）
# - 每个机器人是 BipedalWalker：2 条腿、4 个独立可控关节（左右髋 + 左右膝）
# - 所有机器人**沿 x 方向串联站立**，肩头共同承托一根硬质长条包裹
# - 任务目标: 把包裹**整体向右运送**，越远奖励越多
#
# 奖励机制（合作型 reward shaping）：
# - 包裹向右移动 → 正奖励（按 forward_reward 加权）
# - 包裹向左移动 → 负奖励
# - 任一机器人摔倒 → 该机器人额外 -10
# - 包裹掉出右边界 → episode 结束（reward 0）
#
# 失败条件：任一机器人 hull 触地或包裹掉落，会拖累所有人。
#
# ────────────────────────────────────────
# ## 四类角色定义（MultiWalker 场景下）
#
# - 稳定节点：姿态平稳、紧跟队列、对包裹支撑良好、无明显异常的 walker。
# - 风险节点：姿态倾斜过大、跌倒倾向明显、严重掉队/拥挤、或脱离包裹。
# - 恢复节点：曾出现风险但正在恢复（重新跟上队列、姿态正在恢复平衡）。
# - 源头节点：**当前环境下第一个出现问题的 walker**——即所有出问题的 walker
#   中，最早进入异常状态的那一个。若所有 walker 都很平稳，
#   则该轮可以没有"源头节点"。
# """.rstrip()

_PROMPT_HEADER = """
你是一位「多智能体协作搬运」任务的资深分析师。下面是环境与任务的核心说明，
随后给出当前时刻所有 walker（双足机器人）的状态快照。请综合判断后，
为每一个 walker 选一个角色（三选一）。

────────────────────────────────────────
## 环境与任务说明（MultiWalker，PettingZoo SISL）

MultiWalker 是多智能体协作环境：**N 个双足机器人**共同支撑一根长条包裹
（package），在地形上向右移动。

- 机器人数量: 当前 N = {n_walkers}（可配置 2~10）
- 每个机器人是 BipedalWalker：2 条腿、4 个独立可控关节（左右髋 + 左右膝）
- 所有机器人**沿 x 方向串联站立**，肩头共同承托一根硬质长条包裹
- 任务目标: 把包裹**整体向右运送**，越远奖励越多

奖励机制（合作型 reward shaping）：
- 包裹向右移动 → 正奖励（按 forward_reward 加权）
- 包裹向左移动 → 负奖励
- 任一机器人摔倒 → 该机器人额外 -10
- 包裹掉出右边界 → episode 结束（reward 0）

失败条件：任一机器人 hull 触地或包裹掉落，会拖累所有人。

────────────────────────────────────────
## 三类角色定义（MultiWalker 当前版本）

- 常规节点：当前既不是主要问题来源，也不是关键支撑位；即使它正常波动，对整体包裹稳定影响较小。
- 支撑节点：当前承担关键支撑、关键受力或关键协同位置；它对包裹平衡和队形稳定很重要。
- 问题节点：当前确有异常，正在直接拖累系统；常见表现包括明显倾斜、跌倒倾向、已经脱出包裹、或破坏包裹受力平衡。

重要提醒：
- 不要机械只看单个派生字段，必须把时态字段与拓扑、地形、包裹支撑关系交叉核对
- MultiWalker 两端 walker 天然更靠近包裹边缘，末端 coverage 偏低不自动等于问题
- 如果某个 walker 处在关键包裹支撑位，即使当前没出问题，也更可能属于支撑节点而非常规节点
""".rstrip()

_TOPOLOGY_INTRO = """
────────────────────────────────────────
## 当前拓扑结构（空间布局）

说明：坐标 (x, y) 为 Box2D 仿真坐标系，1 单位的语义尺度约等于 1 米。

### 全局地形（本 episode 固定）
- 地形总长度: {total_length:.2f}
- 地形模式: {mode}
- 高度区间: [{min_height:.2f}, {max_height:.2f}]    起伏幅度: {height_range:.2f}

### Walker 空间布局
""".rstrip()

_LAYOUT_TABLE_HEADER = """
| Walker     | 位置 (x, y)         | 脚下地形 y | 当前坡度 | 前方坡度 | 周围颠簸度 |
|------------|---------------------|------------|----------|----------|------------|
""".strip()

_LAYOUT_TABLE_ROW = (
    "| {walker_id:<10} | ({pos_x:>5.2f}, {pos_y:>5.2f})    "
    "| {ground_y:>6.2f}   | {local_slope:>+6.3f} | {slope_ahead:>+6.3f} | {bumpiness:>6.3f}    |"
)

_LAYOUT_TABLE_NOTE = """
  - 当前坡度=脚下 ±1 步差分；前方坡度=向右 5 步斜率；颠簸度=周围 ±3 步高度极差
  - 经验上 |坡度| > 0.3 可视为陡坡；颠簸度 > 1.0 可视为崎岖
""".strip()

_SPACING_INTRO = """
### Walker 之间的相对间距（沿 x 方向）
""".strip()

_SPACING_NOTE = """
  - 间距 < 1.5 往往偏拥挤；间距偏大本身不一定是问题，要结合支撑关系一起看
""".strip()

_PACKAGE_BLOCK = """
### 共享包裹
- 位置: ({pkg_x:.2f}, {pkg_y:.2f})    倾斜角: {pkg_angle:+.3f} 弧度    长度: {pkg_length:.2f}
- 包裹两端 x 坐标: 左 = {pkg_left:.2f}，右 = {pkg_right:.2f}

  |倾角| > 0.3 视为危险倾斜
""".rstrip()

_SUPPORT_INTRO = """
### Walker 与包裹的支撑关系（关键 ★）
""".strip()

_SUPPORT_TABLE_HEADER = """
| Walker     | 距包裹中心 | 距包裹左端 | 距包裹右端 | 支撑覆盖率 | 状态        |
|------------|------------|------------|------------|------------|-------------|
""".strip()

_SUPPORT_TABLE_ROW = (
    "| {walker_id:<10} | {pkg_offset_x:>+6.2f}    | {pkg_left_margin:>+6.2f}    "
    "| {pkg_right_margin:>+6.2f}    | {support_coverage:>6.2f}    | {status:<11} |"
)

_SUPPORT_NOTE = """
  字段说明：
  - 左/右 margin：正数=仍在包裹下方；负数=已脱出对应边缘
  - support_coverage：0~1，1=完全覆盖，0.5=只覆盖一半，0=完全脱出；越低越接近脱出
  - 注意：末端 walker 天然更靠近边缘；若 margin 仍为正、包裹倾角小、hull_angle 不大，
    那么 0.4~0.7 的 coverage 仍可能是正常支撑
""".strip()

_DYNAMICS_INTRO = """
────────────────────────────────────────
## 所有 walker 动态状态
""".rstrip()

_DYNAMICS_BLOCK_TEMPLATE = """
### Walker {walker_id}  (idx={walker_idx}/{n_walkers})
- 身体倾角: {hull_angle:+.3f} 弧度  (|值| > 0.3 视为倾斜大)
- 线速度: vx={vel_x:+.3f}  vy={vel_y:+.3f}    是否摔倒: {fallen_str}
- 控制目标: target_v={target_v:.3f}  target_h={target_h:.3f}   (仅 move 场景有意义)
- 严重度历史（最近{history_len}次，含本次）: {severity_trail}    趋势: {trend}
- 派生报警（仅供参考，不是硬规则）: 当前是否出问题={currently_problematic_str}    窗内是否曾出问题={had_problem_str}
- 窗内首次超阈值（仅供参考）: {first_cross_str}
""".rstrip()

# Legacy 旧四类判别 footer（保留备查，先不删除）
# _PROMPT_FOOTER = """
# ────────────────────────────────────────
# ## 判别要点（按以下规则严格判定；reasoning 必须引用具体数字）
#
# 判定流程：扫描每个 walker 的 4 个派生字段（**当前是否出问题**、**窗内是否曾出问题**、
# **趋势**、**窗内首次超阈值**），按下表分类。所有判定**只看滑动窗口**，
# 不依赖跨调用的永久标记——状态机可逆，walker 一旦稳下来就能回到稳定。
#
# | 角色     | 判定规则（4 个派生字段必须同时满足）                              |
# |----------|-----------------------------------------------------------------|
# | 稳定节点 | 当前否 AND 窗内否（全程平稳，即便它历史上曾出过问题，只要窗内全部 ≤ 0.3 就回到稳定）|
# | 风险节点 | 当前是                                                          |
# | 恢复节点 | 当前否 AND 窗内是（已恢复但窗内仍可见痕迹，过渡态）              |
# | 源头节点 | 在所有**当前是**的 walker 中，**窗内首次超阈值的次数最大**的那一个（即最早开始出问题）|
#
# 源头节点的特殊规则：
# - 源头**至多 1 个**（多个并列最早时，取当前 severity 最大的）
# - 源头**可以 0 个**（如果没有任何 walker 当前出问题）
# - 源头**必须当前仍在出问题**——已经恢复的不算源头
# - 源头标签**取代**风险标签（不会同时标两个）
#
# ★ 严格要求：
# 1. reasoning 里必须**直接引用 prompt 里出现过的具体数字或字段**
#    （如"severity_trail=0.10→0.45→0.55，趋势恶化中"）
# 2. 不允许凭"vx 偏大"或"位置在最右"这种间接观察判风险——
#    必须先看 severity 历史和支撑覆盖率，再下结论
# 3. 若 reasoning 没引用具体字段，视为推理无依据，应改判为稳定节点
#
# ★ 以下情况**不算**问题，不要误判为风险：
#    - 与邻居间距大（平地上完全可以）
#    - vy 略有起伏（正常步态）
#    - 包裹倾角 < 0.1（小幅晃动正常）
#    - hull_angle 在 ±0.2 以内（正常步态）
# """.strip()

_PROMPT_FOOTER = """
────────────────────────────────────────
## 判别要点（先看派生字段，再做物理复核；物理复核优先）

请按下面顺序判断，不要跳步：

### 第 1 步：先找当前明确的“问题节点”
以下信号若同时出现 2 项及以上，通常可视为问题节点：
- 当前是否出问题=是
- support_coverage 很低，尤其 < 0.4；或左右 margin 出现负数（已经脱出边缘）
- hull_angle 明显偏大（接近或超过 0.3）
- severity_trail 在最近几次中持续偏高、持续异常或恶化
- 包裹倾角、邻居间距、支撑失衡能与该 walker 的位置相互印证

### 第 2 步：再找关键“支撑节点”
- 位于包裹关键受力位置，若它失稳会直接影响整体平衡
- support_coverage 高、margin 安全，明显承担主要支撑
- 与问题节点相邻，正在帮忙维持包裹和队形稳定
- 当前没出问题，并且物理位置上对系统稳定很关键

### 第 3 步：剩下的再看是不是“常规节点”
若某个 walker：
- 当前没有明确异常链条
- 当前也不处于关键包裹支撑位
- 对整体失衡的解释作用较弱
则可判为常规节点。

容易误判的情况：
- 末端 walker 的 coverage 只有 0.4~0.7，但对应边缘 margin 仍为正，且包裹倾角 < 0.1、
  hull_angle 在 ±0.2 内、趋势也不恶化：这往往仍是正常支撑，不应仅凭 coverage 判为问题
- 间距稍微变大本身不等于故障；平地、低颠簸、小倾角下，队伍被拉开仍可能是正常队形
- vy 小幅波动、局部小坡度、小包裹晃动都可能是正常步态

""".strip()

# reasoning 要求（当前关闭，仅保留备查）：
# 1. 每个 walker 的 reasoning 都必须直接引用 prompt 里的具体数字或字段
# 2. reasoning 至少同时引用 1 个时态字段和 1 个物理字段，例如 severity_trail / 趋势 / 当前是否出问题 + support_coverage / margin / 包裹倾角 / hull_angle
# 3. 若判为支撑节点，要说明为什么是关键支撑位；若判为问题节点，要说明它怎样拖累整体


# ────────────────────────────────────────────────────────────────
# Prompt 拼装函数
# ────────────────────────────────────────────────────────────────
def _format_terrain_section(
    snapshots: dict[str, MWWalkerSnapshot],
    terrain: TerrainSummary,
    package: PackageState,
) -> str:
    """拼出 [2] TOPOLOGY 段。"""
    mode = "困难（含障碍 / 坑 / 台阶）" if terrain.hardcore else "普通（仅起伏，无障碍）"
    intro = _TOPOLOGY_INTRO.format(
        total_length=terrain.total_length,
        mode=mode,
        max_height=terrain.max_height,
        min_height=terrain.min_height,
        height_range=terrain.height_range,
    )

    # walker 布局表
    rows = [_LAYOUT_TABLE_HEADER]
    for snap in snapshots.values():
        t = snap.topology
        rows.append(
            _LAYOUT_TABLE_ROW.format(
                walker_id=snap.walker_id,
                pos_x=t.pos_x,
                pos_y=t.pos_y,
                ground_y=t.ground_y,
                local_slope=t.local_slope,
                slope_ahead=t.slope_ahead,
                bumpiness=t.bumpiness,
            )
        )
    layout_table = "\n".join(rows)

    # 邻居间距
    snaps_list = list(snapshots.values())
    spacing_lines = []
    for i in range(len(snaps_list) - 1):
        cur, nxt = snaps_list[i], snaps_list[i + 1]
        dx = nxt.topology.pos_x - cur.topology.pos_x
        spacing_lines.append(f"- {cur.walker_id} → {nxt.walker_id}: {dx:.2f}")
    spacing_block = (
        f"{_SPACING_INTRO}\n" + "\n".join(spacing_lines) + f"\n\n  {_SPACING_NOTE}"
        if spacing_lines
        else f"{_SPACING_INTRO}\n（仅 1 个 walker，无邻居间距）"
    )

    # 包裹（含两端 x 坐标）
    pkg_half = package.length / 2.0
    package_block = _PACKAGE_BLOCK.format(
        pkg_x=package.pos_x,
        pkg_y=package.pos_y,
        pkg_angle=package.angle,
        pkg_length=package.length,
        pkg_left=package.pos_x - pkg_half,
        pkg_right=package.pos_x + pkg_half,
    )

    # 支撑关系表（每个 walker 对包裹的覆盖情况）
    support_rows = [_SUPPORT_TABLE_HEADER]
    for snap in snapshots.values():
        t = snap.topology
        support_rows.append(
            _SUPPORT_TABLE_ROW.format(
                walker_id=snap.walker_id,
                pkg_offset_x=t.pkg_offset_x,
                pkg_left_margin=t.pkg_left_margin,
                pkg_right_margin=t.pkg_right_margin,
                support_coverage=t.support_coverage,
                status=_support_status(t),
            )
        )
    support_block = (
        f"{_SUPPORT_INTRO}\n"
        + "\n".join(support_rows)
        + f"\n\n  {_SUPPORT_NOTE}"
    )

    return (
        f"{intro}\n"
        f"{layout_table}\n\n"
        f"  {_LAYOUT_TABLE_NOTE}\n\n"
        f"{spacing_block}\n\n"
        f"{package_block}\n\n"
        f"{support_block}"
    )


def _support_status(t: WalkerTopology) -> str:
    """根据支撑覆盖率给出简短状态标签（让 LLM 一眼能扫）。"""
    if t.support_coverage >= 0.95:
        return "完全支撑"
    if t.support_coverage >= 0.7:
        return "支撑充分"
    if t.support_coverage >= 0.4:
        return "支撑减半 ⚠"
    if t.support_coverage > 0.0:
        return "几乎脱出 ⚠⚠"
    return "已脱出 ✗"


def _format_dynamics_section(snapshots: dict[str, MWWalkerSnapshot]) -> str:
    """拼出 [3] DYNAMICS 段。"""
    blocks = []
    for snap in snapshots.values():
        d = snap.dynamics
        h = snap.history
        if h is None:
            # 首次调用兜底（实际不会走到——manager 总会先 _update_history）
            severity_trail_str = "（暂无）"
            trend_str = "未知"
            currently_problematic_str = "未知"
            had_problem_str = "未知"
            first_cross_str = "未知"
        else:
            severity_trail_str = " → ".join(f"{s:.2f}" for s in h.severity_trail)
            trend_str = h.trend
            currently_problematic_str = "是" if h.currently_problematic else "否"
            had_problem_str = "是" if h.had_problem_in_window else "否"
            first_cross_str = (
                f"{h.first_crossed_calls_ago} 次调用之前"
                if h.first_crossed_calls_ago is not None
                else "窗内未超阈值"
            )

        blocks.append(
            _DYNAMICS_BLOCK_TEMPLATE.format(
                walker_id=snap.walker_id,
                walker_idx=snap.walker_idx,
                n_walkers=snap.n_walkers,
                hull_angle=d.hull_angle,
                vel_x=d.vel_x,
                vel_y=d.vel_y,
                fallen_str="是" if d.is_fallen else "否",
                target_v=d.target_v,
                target_h=d.target_h,
                history_len=_HISTORY_LEN,
                severity_trail=severity_trail_str,
                trend=trend_str,
                currently_problematic_str=currently_problematic_str,
                had_problem_str=had_problem_str,
                first_cross_str=first_cross_str,
            )
        )
    return f"{_DYNAMICS_INTRO}\n" + "\n".join(blocks)


def _build_batch_prompt(
    snapshots: dict[str, MWWalkerSnapshot],
    terrain: TerrainSummary,
    package: PackageState,
    n_walkers: int,
) -> str:
    """把四段拼成完整 prompt。"""
    header = _PROMPT_HEADER.format(n_walkers=n_walkers)
    topology = _format_terrain_section(snapshots, terrain, package)
    dynamics = _format_dynamics_section(snapshots)
    return f"{header}\n\n{topology}\n\n{dynamics}\n\n{_PROMPT_FOOTER}"


# ════════════════════════════════════════════════════════════════
# PettingZooMWLLMManager：单次批量调用
# ════════════════════════════════════════════════════════════════
@final
class PettingZooMWLLMManager(LLMManager[Any, TEnv, TEnvRaw, ObsType, StateType]):
    parent_env: "PettingZooMWLLMEnv"

    def __init__(
        self,
        parent_env: Any,
        env: TEnv,
        real_env: TEnvRaw,
        llm_config: Union[LLMConfig, None],
    ):
        from ..pettingzoo_mw_llm_env import PettingZooMWLLMEnv  # noqa: F401

        self.parent_env = parent_env
        super().__init__(parent_env, env, real_env, llm_config)
        self.token_usage = -1
        self.time_usage = -1
        self.last_prompt: str = ''
        self.last_response_raw: str = ''
        self.last_reasoning: dict[str, str] = {}
        # ── inspect 模式（落盘 PNG + JSON）的 episode 计数 ──
        # 通过"cur_step 是否回退"自动检测 episode 切换，无需 Runner 配合
        self._inspect_episode_idx: int = 0
        self._inspect_last_step: int = -1
        # ── 时态状态（per-walker 严重度滑动窗口） ──
        # 每 walker 独立保留最近 K 次 severity；新 episode 自动清空
        # 不再维护跨调用的"首次出问题"永久标记——所有判定都从滑动窗口派生
        self._severity_history: dict[str, deque] = {}
        self._last_seen_step: int = -1

    # ════════════════════════════════════════════════════════════
    # 主路径：所有 walker 一次批量调用
    # ════════════════════════════════════════════════════════════
    def execute_llm_all_agents(
        self, obses: list[ObsType], global_state: StateType
    ) -> dict[str, Role]:
        """把所有 walker 的状态（拓扑 + 动态）合并为一条 prompt，单次 LLM 调用。"""
        agents = list(self.parent_env.agents)
        n_walkers = self.parent_env.n_agents

        # package 先算，walker 快照依赖它（算支撑覆盖率）
        package = self._snapshot_package()
        snapshots = {
            agent_id: self._snapshot_walker(agent_id, idx, n_walkers, np.asarray(obs), package)
            for idx, (agent_id, obs) in enumerate(zip(agents, obses))
        }
        terrain = _build_terrain_summary(self.real_env)

        # ── 更新时态状态，把 history 写回 snapshot ──
        self._update_history(snapshots)

        prompt = _build_batch_prompt(snapshots, terrain, package, n_walkers)
        self.last_prompt = prompt

        try:
            result = ask_roles_batch(
                self.llm_client,
                RoleLLMConfig(
                    model=self.llm_config.model,
                    api_key=self.llm_config.api_key,
                    base_url=self.llm_config.base_url,
                ),
                prompt,
                agents,
                allowed_roles=MW_THREE_ROLE_SET,
                fallback_role=Role.ROUTINE,
                # 角色只输出 roles；reasoning 输出约束暂时关闭。
                include_reasoning=False,
            )
        except Exception as e:
            print(f"[mw_llm_role] BATCH FAIL: {type(e).__name__}: {e}")
            self.token_usage = -1
            self.time_usage = -1
            self.last_response_raw = ''
            self.last_reasoning = {}
            self.parent_env.cur_roles = {}
            return {}

        self.token_usage = result.tokens
        self.time_usage = result.time_sec
        self.last_response_raw = result.response_raw
        self.last_reasoning = dict(getattr(result, 'reasoning', {}))
        self.parent_env.cur_roles = result.roles

        # ── 调试落盘：LLM_ROLE_INSPECT_DIR 非空时写 PNG + JSON ──
        inspect_dir = os.environ.get("LLM_ROLE_INSPECT_DIR")
        if inspect_dir:
            self._dump_inspect(inspect_dir, result)

        return result.roles

    def _update_history(self, snapshots: dict[str, MWWalkerSnapshot]) -> None:
        """维护 per-walker severity 滑动窗口；写回 snapshot.history。

        所有派生字段都从 severity_trail 算出来，无任何跨调用的永久标记。
        状态机可逆——walker 一旦从风险/恢复变好，下次调用可以直接回到稳定。

        副作用：检测到 cur_step 回退（新 episode）时清空所有历史。
        """
        cur_step = int(getattr(self.parent_env, "cur_step", 0))

        # 新 episode 检测：cur_step 回退 → 清空
        if 0 <= cur_step < self._last_seen_step:
            self._severity_history.clear()
        self._last_seen_step = cur_step

        for wid, snap in snapshots.items():
            severity = _compute_severity(snap)

            # 历史 deque（按需懒建）
            hist = self._severity_history.setdefault(
                wid, deque(maxlen=_HISTORY_LEN)
            )
            hist.append(severity)

            trail = list(hist)
            snap.history = WalkerHistory(
                severity_trail=trail,
                trend=_describe_trend(trail),
                currently_problematic=trail[-1] > _PROBLEM_THRESHOLD,
                had_problem_in_window=any(s > _PROBLEM_THRESHOLD for s in trail),
                first_crossed_calls_ago=_first_cross_calls_ago(trail),
            )

    def _dump_inspect(self, out_dir: str, result: Any) -> None:
        """落盘当前 LLM 调用的现场快照。"""
        cur_step = int(getattr(self.parent_env, "cur_step", 0))
        # cur_step 回退 = 新 episode（reset 把它清零）
        if 0 <= cur_step < self._inspect_last_step:
            self._inspect_episode_idx += 1
        self._inspect_last_step = cur_step

        dump_inspection(
            out_dir=out_dir,
            episode_idx=self._inspect_episode_idx,
            step=cur_step,
            raw_env=self.real_env,
            prompt=result.prompt,
            response_raw=result.response_raw,
            roles={k: v.value for k, v in result.roles.items()},
            reasoning=getattr(result, "reasoning", {}),
        )

    # ────────────────────────────────────────────────────────────
    # Snapshot 抽取：从 real_env.walkers[i].hull 拿真实物理量
    # ────────────────────────────────────────────────────────────
    def _snapshot_walker(
        self,
        agent_id: str,
        walker_idx: int,
        n_walkers: int,
        obs: np.ndarray,
        package: "PackageState",
    ) -> MWWalkerSnapshot:
        flat = obs.flatten()
        topology = self._snapshot_topology(walker_idx, n_walkers, package)
        dynamics = self._snapshot_dynamics(walker_idx, flat)
        return MWWalkerSnapshot(
            walker_id=agent_id,
            walker_idx=walker_idx,
            n_walkers=n_walkers,
            topology=topology,
            dynamics=dynamics,
            raw_obs=[float(x) for x in flat],
        )

    def _snapshot_topology(
        self, walker_idx: int, n_walkers: int, package: "PackageState"
    ) -> WalkerTopology:
        """从 real_env.walkers[idx].hull.position + terrain + package 抽空间信息。"""
        walker = self.real_env.walkers[walker_idx]
        if walker.hull is None:  # 还没 reset / 已销毁
            return WalkerTopology(
                pos_x=0.0, pos_y=0.0,
                ground_y=0.0, local_slope=0.0, slope_ahead=0.0, bumpiness=0.0,
                dist_to_left=float("nan"), dist_to_right=float("nan"),
                pkg_offset_x=float("nan"), pkg_left_margin=float("nan"),
                pkg_right_margin=float("nan"), support_coverage=0.0,
            )
        pos = walker.hull.position
        pos_x, pos_y = float(pos.x), float(pos.y)

        ter = _terrain_around(self.real_env, pos_x)

        # 邻居间距：以 walker_idx 为基准前后看
        def _neighbor_dx(j: int) -> float:
            if 0 <= j < n_walkers:
                other = self.real_env.walkers[j]
                if other.hull is not None:
                    return float(abs(other.hull.position.x - pos_x))
            return float("nan")

        # ── 与包裹的支撑关系 ──
        pkg_half = package.length / 2.0
        pkg_left = package.pos_x - pkg_half
        pkg_right = package.pos_x + pkg_half
        # walker hull 的水平范围
        hull_left = pos_x + _HULL_X_MIN
        hull_right = pos_x + _HULL_X_MAX
        # 重合区间长度
        overlap = max(0.0, min(hull_right, pkg_right) - max(hull_left, pkg_left))
        support_coverage = overlap / _HULL_WIDTH  # 0~1

        return WalkerTopology(
            pos_x=pos_x,
            pos_y=pos_y,
            ground_y=ter["ground_y"],
            local_slope=ter["local_slope"],
            slope_ahead=ter["slope_ahead"],
            bumpiness=ter["bumpiness"],
            dist_to_left=_neighbor_dx(walker_idx - 1),
            dist_to_right=_neighbor_dx(walker_idx + 1),
            pkg_offset_x=pos_x - package.pos_x,
            pkg_left_margin=pos_x - pkg_left,
            pkg_right_margin=pkg_right - pos_x,
            support_coverage=support_coverage,
        )

    def _snapshot_dynamics(self, walker_idx: int, flat: np.ndarray) -> WalkerDynamics:
        """从 hull.angle / hull.linearVelocity + fallen_walkers 抽动态量。"""
        walker = self.real_env.walkers[walker_idx]
        if walker.hull is None:
            hull_angle, vel_x, vel_y = 0.0, 0.0, 0.0
        else:
            hull_angle = float(walker.hull.angle)
            vel_x = float(walker.hull.linearVelocity.x)
            vel_y = float(walker.hull.linearVelocity.y)

        try:
            is_fallen = bool(self.real_env.fallen_walkers[walker_idx])
        except (AttributeError, IndexError):
            is_fallen = False

        # target_v/h 仅 move 场景有；其他场景兜底从 obs 切片或 0
        try:
            target_v = float(self.real_env.get_target_v_agent(walker_idx))  # type: ignore[attr-defined]
        except Exception:
            target_v = float(flat[14]) if len(flat) > 14 else 0.0
        try:
            target_h = float(self.real_env.get_target_h_agent(walker_idx))  # type: ignore[attr-defined]
        except Exception:
            target_h = float(flat[15]) if len(flat) > 15 else 0.0

        return WalkerDynamics(
            hull_angle=hull_angle,
            vel_x=vel_x,
            vel_y=vel_y,
            is_fallen=is_fallen,
            target_v=target_v,
            target_h=target_h,
        )

    def _snapshot_package(self) -> PackageState:
        """共享包裹的位置、倾角、长度。"""
        pkg = getattr(self.real_env, "package", None)
        if pkg is None:
            return PackageState(0.0, 0.0, 0.0, 0.0)
        length = float(getattr(self.real_env, "package_length", 0.0))
        return PackageState(
            pos_x=float(pkg.position.x),
            pos_y=float(pkg.position.y),
            angle=float(pkg.angle),
            length=length,
        )

    # ════════════════════════════════════════════════════════════
    # 旧抽象方法：保留以满足 LLMManager 抽象，但已弃用
    # ════════════════════════════════════════════════════════════
    def _from_obs_to_prompt(
        self, obses: list[ObsType], global_state: StateType
    ) -> str:
        raise NotImplementedError(
            "已弃用：mw_llm 改为批量调用，请使用 execute_llm_all_agents"
        )

    def _llm_decision_in_env(self, decisions: dict[str, Any]) -> None:
        # no-op：决策回填在 execute_llm_all_agents 内直接写 cur_roles
        return None
