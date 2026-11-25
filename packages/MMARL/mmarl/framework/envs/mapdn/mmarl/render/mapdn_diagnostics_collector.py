"""
MAPDN 诊断数据收集器

设计哲学：
- 主表是 sgen（agent 视角），bus 是上下文 —— 因为切换策略的对象是 agent，不是 bus
- 每个 sgen 行自带 host_bus + 一阶邻居 bus 电压聚合，单行即可判定"该 sgen 是否要切策略"
- 复用框架的 TransientDetector 做四阶段判定（initializing / steady / transient / collapse）
- 只采原始信号，不集成"应否切换"判定（留给上层数据分析）
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mmarl.framework.core.env.components.transient import (
    TransientDetector,
    TransientDetectorConfig,
)
from mmarl.framework.core.runtime.plugins.optional.render import (
    BaseRenderDataCollector,
    RenderStepContext,
)


# ════════════════════════════════════════════════════════════════════════════════
# 配置
# ════════════════════════════════════════════════════════════════════════════════


def _default_detector_config() -> TransientDetectorConfig:
    """MAPDN 专用的暂态判定参数（与 mapdn_transient/exp_config.py 保持一致）"""
    return TransientDetectorConfig(
        window_size=10,
        delta_steady=0.005,    # pu/step
        delta_collapse=0.05,   # pu/step
        jerk_threshold=0.002,  # pu/step²
        safe_range=(0.95, 1.05),
    )


@dataclass
class MapdnDiagnosticsConfig:
    """诊断收集器配置"""

    detector_config: TransientDetectorConfig = field(default_factory=_default_detector_config)
    record_lines: bool = True
    v_lower: float = 0.95   # 越限下限
    v_upper: float = 1.05   # 越限上限


# ════════════════════════════════════════════════════════════════════════════════
# 工具：环境解包
# ════════════════════════════════════════════════════════════════════════════════


def _unwrap_to_root_env(env: Any) -> Any:
    """从 VecEnv 一路下钻到 VoltageControl 实例。

    HARL runner 的 envs 是 VecEnv 包装；envs[0] 是 EnvInterface（含 root_env 属性）。
    """
    current = env
    if hasattr(current, "envs"):
        envs = getattr(current, "envs")
        if envs:
            current = envs[0]
    return getattr(current, "root_env", current)


def _scalar_reward(rewards: Any) -> float:
    """把任意形状的 rewards 折成一个标量（取第一个 env 的均值）。"""
    if rewards is None:
        return 0.0
    arr = np.asarray(rewards, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return 0.0
    return float(arr.mean())


def _flatten_actions(actions: Any) -> np.ndarray | None:
    """把任意形状的 actions 拍平成 1D ndarray，长度 = n_sgen。

    可能形状：(n_threads, n_agents, action_dim) / (n_agents, action_dim) / list
    """
    if actions is None:
        return None
    arr = np.asarray(actions, dtype=np.float64)
    # 取第一个 thread 后再 flatten
    if arr.ndim == 3:
        arr = arr[0]
    return arr.reshape(-1)


def _violation_severity(vm_pu: float, v_lower: float, v_upper: float) -> float:
    """计算单个节点的越限严重程度（>=0），无越限时为 0。"""
    return max(0.0, v_lower - vm_pu, vm_pu - v_upper)


# ════════════════════════════════════════════════════════════════════════════════
# 主类：MapdnDiagnosticsCollector
# ════════════════════════════════════════════════════════════════════════════════


class MapdnDiagnosticsCollector(BaseRenderDataCollector):
    """MAPDN 诊断数据收集器

    每 step 采集 4 类数据，落到 4 个 list；最终通过 get_results() 暴露给脚本层。

    数据结构（每行一条记录）：
    - sgen_rows:  [step × sgen]   主表，含 host_bus + 邻居电压聚合
    - bus_rows:   [step × bus]    上下文，每节点电压/相角/功率/越限
    - line_rows:  [step × line]   线路负载率
    - step_rows:  [step]          整体（reward / mean_v / phase）
    """

    def __init__(self, cfg: MapdnDiagnosticsConfig | None = None) -> None:
        self.cfg = cfg or MapdnDiagnosticsConfig()
        self._detector = TransientDetector(self.cfg.detector_config)

        # 拓扑缓存（episode 间不变，构建一次即可）
        self._adjacency: dict[int, list[int]] = {}
        self._sgen_to_bus: dict[int, int] = {}
        self._q_limits: dict[int, float] = {}
        self._topology_built = False

        # 数据缓冲
        self._reset_buffers()

    # ─────────────────────────────────────────────────────────────
    # 缓冲管理
    # ─────────────────────────────────────────────────────────────
    def _reset_buffers(self) -> None:
        """清空当前 episode 的数据缓冲（不清拓扑缓存）。"""
        self.sgen_rows: list[dict[str, Any]] = []
        self.bus_rows: list[dict[str, Any]] = []
        self.line_rows: list[dict[str, Any]] = []
        self.step_rows: list[dict[str, Any]] = []
        # 暂态判定历史（每 episode 独立）
        self._v_history: list[float] = []
        self._dv_history: list[float] = []

    # ─────────────────────────────────────────────────────────────
    # Hook 1: episode 开始 —— 构建拓扑（首次）+ 清缓冲 + 重置 detector 历史
    # ─────────────────────────────────────────────────────────────
    def on_episode_start(self, env: Any, episode_idx: int) -> None:
        root_env = _unwrap_to_root_env(env)

        if not self._topology_built:
            self._build_topology(root_env)
            self._topology_built = True

        # 注意：episode 切换时只清 step 缓冲与 detector 历史；
        # 跨 episode 数据应当统一保留到结束（CSV 包含全部 episode）
        self._v_history = []
        self._dv_history = []

    def _build_topology(self, root_env: Any) -> None:
        """一次性构建 sgen↔bus 映射、邻接表、q 上限。

        :param root_env: VoltageControl 实例
        """
        pg = root_env.powergrid

        # ── sgen → host_bus ──
        for sgen_idx in pg.sgen.index:
            self._sgen_to_bus[int(sgen_idx)] = int(pg.sgen.at[sgen_idx, "bus"])

        # ── host_bus → 一阶邻居 bus（基于 line.from_bus / to_bus）──
        adj: dict[int, set[int]] = defaultdict(set)
        for line_idx in pg.line.index:
            f = int(pg.line.at[line_idx, "from_bus"])
            t = int(pg.line.at[line_idx, "to_bus"])
            adj[f].add(t)
            adj[t].add(f)
        self._adjacency = {b: sorted(neigh) for b, neigh in adj.items()}

        # ── 每 sgen 的 q_max ──
        # MAPDN 所有 sgen 共享同一个 action_scale（action_space 是单 agent 的 Box）
        # 优先级：args.action_scale > action_space.high[0] > 1.0 兜底
        q_max_scalar: float = 1.0
        args = getattr(root_env, "args", None)
        action_scale = getattr(args, "action_scale", None) if args is not None else None
        if action_scale is not None and float(action_scale) > 0:
            q_max_scalar = float(action_scale)
        else:
            action_space = getattr(root_env, "action_space", None)
            if action_space is not None and hasattr(action_space, "high"):
                high = np.asarray(action_space.high).reshape(-1)
                if high.size > 0 and abs(high[0]) > 0:
                    q_max_scalar = float(abs(high[0]))

        for sgen_idx in self._sgen_to_bus:
            self._q_limits[sgen_idx] = q_max_scalar

    # ─────────────────────────────────────────────────────────────
    # Hook 2: 每步采集
    # ─────────────────────────────────────────────────────────────
    def on_step(self, ctx: RenderStepContext) -> None:
        root_env = _unwrap_to_root_env(ctx.env)
        pg = getattr(root_env, "powergrid", None)
        if pg is None:
            return

        actions = _flatten_actions(ctx.actions)
        vm_pu = pg.res_bus["vm_pu"]
        v_lower = self.cfg.v_lower
        v_upper = self.cfg.v_upper

        self._collect_sgen_rows(ctx, pg, vm_pu, actions, v_lower, v_upper)
        self._collect_bus_rows(ctx, pg, v_lower, v_upper)
        if self.cfg.record_lines:
            self._collect_line_rows(ctx, pg)
        self._collect_step_row(ctx, pg, vm_pu, v_lower, v_upper)

    # ── 子流程 1：sgen 主表 ──
    def _collect_sgen_rows(
        self,
        ctx: RenderStepContext,
        pg: Any,
        vm_pu: Any,
        actions: np.ndarray | None,
        v_lower: float,
        v_upper: float,
    ) -> None:
        for sgen_idx in pg.sgen.index:
            sgen_idx_int = int(sgen_idx)
            host_bus = self._sgen_to_bus[sgen_idx_int]
            neighbors = self._adjacency.get(host_bus, [])

            q_actual = float(pg.sgen.at[sgen_idx, "q_mvar"])
            p_mw = float(pg.sgen.at[sgen_idx, "p_mw"])
            root_env = _unwrap_to_root_env(ctx.env)
            root_s_max = getattr(root_env, "s_max", None)
            if root_s_max is not None and sgen_idx_int < len(root_s_max):
                q_max = float(root_s_max[sgen_idx_int])
            else:
                q_max = self._q_limits.get(sgen_idx_int, 1.0)

            local_v = float(vm_pu.loc[host_bus])

            if neighbors:
                neigh_v = vm_pu.loc[neighbors].to_numpy()
                neighbor_mean = float(neigh_v.mean())
                neighbor_min = float(neigh_v.min())
                neighbor_max_severity = float(
                    max(_violation_severity(v, v_lower, v_upper) for v in neigh_v)
                )
            else:
                neighbor_mean = None
                neighbor_min = None
                neighbor_max_severity = 0.0

            action_value = (
                float(actions[sgen_idx_int])
                if actions is not None and sgen_idx_int < len(actions)
                else None
            )

            self.sgen_rows.append({
                "episode_idx": ctx.episode_idx,
                "step": ctx.step_idx,
                "sgen_idx": sgen_idx_int,
                # ── sgen 自身状态 ──
                "action": action_value,
                "q_mvar_actual": q_actual,
                "q_max": q_max,
                "q_utilization_pct": abs(q_actual) / q_max * 100.0,
                "p_mw": p_mw,
                # ── host bus（自己挂的 bus）──
                "host_bus_id": host_bus,
                "local_vm_pu": local_v,
                "local_violation": not (v_lower <= local_v <= v_upper),
                "local_violation_severity": _violation_severity(local_v, v_lower, v_upper),
                # ── 一阶邻居 bus ──
                "neighbor_bus_ids": json.dumps(neighbors),
                "n_neighbors": len(neighbors),
                "neighbor_mean_vm_pu": neighbor_mean,
                "neighbor_min_vm_pu": neighbor_min,
                "neighbor_max_violation_severity": neighbor_max_severity,
            })

    # ── 子流程 2：bus 上下文表 ──
    def _collect_bus_rows(
        self,
        ctx: RenderStepContext,
        pg: Any,
        v_lower: float,
        v_upper: float,
    ) -> None:
        res_bus = pg.res_bus
        for bus_idx in res_bus.index:
            vm = float(res_bus.at[bus_idx, "vm_pu"])
            self.bus_rows.append({
                "episode_idx": ctx.episode_idx,
                "step": ctx.step_idx,
                "bus_idx": int(bus_idx),
                "vm_pu": vm,
                "va_degree": float(res_bus.at[bus_idx, "va_degree"]),
                "p_mw": float(res_bus.at[bus_idx, "p_mw"]),
                "q_mvar": float(res_bus.at[bus_idx, "q_mvar"]),
                "violation": not (v_lower <= vm <= v_upper),
                "violation_severity": _violation_severity(vm, v_lower, v_upper),
            })

    # ── 子流程 3：线路表 ──
    def _collect_line_rows(self, ctx: RenderStepContext, pg: Any) -> None:
        res_line = pg.res_line
        for line_idx in res_line.index:
            self.line_rows.append({
                "episode_idx": ctx.episode_idx,
                "step": ctx.step_idx,
                "line_idx": int(line_idx),
                "loading_percent": float(res_line.at[line_idx, "loading_percent"]),
                "p_from_mw": float(res_line.at[line_idx, "p_from_mw"]),
                "q_from_mvar": float(res_line.at[line_idx, "q_from_mvar"]),
            })

    # ── 子流程 4：整体 + 暂态阶段 ──
    def _collect_step_row(
        self,
        ctx: RenderStepContext,
        pg: Any,
        vm_pu: Any,
        v_lower: float,
        v_upper: float,
    ) -> None:
        vm_arr = vm_pu.to_numpy()
        mean_v = float(vm_arr.mean())

        # 更新历史 + 计算阶段（detector 内部用 window_size 截取最近窗）
        if self._v_history:
            dv = mean_v - self._v_history[-1]
        else:
            dv = 0.0
        self._v_history.append(mean_v)
        self._dv_history.append(dv)

        phase = self._detector.detect(self._v_history, self._dv_history)
        phase_code = self._detector.phase_to_code(phase)

        violation_mask = (vm_arr < v_lower) | (vm_arr > v_upper)

        self.step_rows.append({
            "episode_idx": ctx.episode_idx,
            "step": ctx.step_idx,
            "reward": _scalar_reward(ctx.rewards),
            "mean_vm_pu": mean_v,
            "max_vm_pu": float(vm_arr.max()),
            "min_vm_pu": float(vm_arr.min()),
            "max_dev": float(np.abs(vm_arr - 1.0).max()),
            "n_violation": int(violation_mask.sum()),
            "violation_ratio": float(violation_mask.mean()),
            "total_q_mvar": float(pg.sgen["q_mvar"].sum()),
            "transient_phase": phase,
            "transient_phase_code": phase_code,
        })

    # ─────────────────────────────────────────────────────────────
    # 输出
    # ─────────────────────────────────────────────────────────────
    def get_results(self) -> dict[str, Any]:
        return {
            "sgen_rows": self.sgen_rows,
            "bus_rows": self.bus_rows,
            "line_rows": self.line_rows,
            "step_rows": self.step_rows,
        }
