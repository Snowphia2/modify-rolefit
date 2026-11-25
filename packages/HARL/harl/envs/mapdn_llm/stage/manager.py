from __future__ import annotations

import json
import math
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from harl.common.llm_role import LLMConfig, Role, ask_stage_switch, build_client
from harl.envs.mapdn_llm.mapdn_llm_manager import MapdnLLMManager


@dataclass
class StageSelectorOutput:
    """策略切换接口的输出：只负责建议 target_stage。"""

    target_stage: str
    reasoning: str = ""
    tokens: int = -1
    time_sec: float = -1.0
    prompt: str = ""
    response_raw: str = ""


class BaseStageSelector(ABC):
    mode: str

    @abstractmethod
    def select_target_stage(
        self,
        roles: dict[str, Role],
        current_stage: str,
        step_idx: int,
        obses: list[np.ndarray] | None = None,
    ) -> StageSelectorOutput:
        pass


class LLMStageSelector(BaseStageSelector):
    mode = "llm"

    def __init__(self, cfg: LLMConfig, llm_manager: MapdnLLMManager) -> None:
        self.client, self.cfg = build_client(cfg)
        self.llm_manager = llm_manager

    def _append_log(
        self,
        *,
        step_idx: int,
        current_stage: str,
        roles: dict[str, Role],
        result: Any,
    ) -> None:
        log_path = os.environ.get("STAGE_SWITCH_LLM_LOG_PATH")
        if not log_path:
            return
        payload = {
            "step": step_idx,
            "current_stage": current_stage,
            "roles": {agent_id: role.value for agent_id, role in sorted(roles.items())},
            "target_stage": result.stage.value,
            "reasoning": result.reasoning,
            "tokens": result.tokens,
            "time_sec": result.time_sec,
            "prompt": result.prompt,
            "response_raw": result.response_raw,
        }
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def select_target_stage(
        self,
        roles: dict[str, Role],
        current_stage: str,
        step_idx: int,
        obses: list[np.ndarray] | None = None,
    ) -> StageSelectorOutput:
        prompt = build_stage_switch_prompt(
            step_idx=step_idx,
            current_stage=current_stage,
            roles=roles,
            llm_manager=self.llm_manager,
            obses=obses,
        )
        result = ask_stage_switch(self.client, self.cfg, prompt, include_reasoning=False)
        self._append_log(
            step_idx=step_idx,
            current_stage=current_stage,
            roles=roles,
            result=result,
        )
        return StageSelectorOutput(
            target_stage=result.stage.value,
            reasoning=result.reasoning,
            tokens=result.tokens,
            time_sec=result.time_sec,
            prompt=result.prompt,
            response_raw=result.response_raw,
        )


class RuleByProblemCountStageSelector(BaseStageSelector):
    """按角色 LLM 输出的问题节点数选择阶段，不调用阶段 LLM。"""

    mode = "rule_by_problem_count"

    def select_target_stage(
        self,
        roles: dict[str, Role],
        current_stage: str,
        step_idx: int,
        obses: list[np.ndarray] | None = None,
    ) -> StageSelectorOutput:
        problem_count = sum(role == Role.PROBLEM for role in roles.values())
        if problem_count == 0:
            target_stage = "balanced"
        elif problem_count == 1:
            target_stage = "redistribution"
        else:
            target_stage = "stabilization"
        return StageSelectorOutput(
            target_stage=target_stage,
            reasoning=f"人工规则：问题节点数={problem_count}，因此选择 {target_stage}",
        )


def build_mapdn_stage_selector(
    llm_manager: MapdnLLMManager,
    llm_cfg: LLMConfig | None,
    mode: str = "llm",
) -> BaseStageSelector:
    if mode == "llm":
        if llm_cfg is None:
            raise RuntimeError("mode=llm 时 llm_cfg 不能为空")
        return LLMStageSelector(llm_cfg, llm_manager)
    if mode == "rule_by_problem_count":
        return RuleByProblemCountStageSelector()
    raise RuntimeError(f"不支持的 stage selector mode: {mode}")


_STAGE_PROMPT_HEADER = """
你是一位主动配电网（MAPDN）电压调控任务中的策略评审专家。下面给出当前所有节点的
电压与角色摘要、全局电压统计、当前控制器使用的 confirmed_stage，以及若干工况说明占位字段。

你的任务不是重新给节点分角色，而是为控制器评估：
此刻更适合继续使用哪一种策略模型（target_stage）。

────────────────────────────────────────
## 任务说明（MAPDN 多节点电压控制）

系统当前只允许三种策略阶段：
- balanced: 普通策略。对应整体正常或扰动很轻的工况。
- redistribution: 中等策略。对应局部风险明显、但问题仍相对局部化的工况。
- stabilization: 强化策略。对应多点问题、越限扩散、或恢复压力显著上升的工况。

职责边界：
- 你只输出 `target_stage`
- 真正是否执行切换，由外部控制器决定
- 不要重新定义角色，只基于提供的 roles 和电压状态做阶段建议

注意：
- 目前有些工况说明字段还未从 rollout/compare 脚本正式传入，若看到空字段，按“未知但未提供”处理
- 你仍必须主要依据 roles 分布、节点电压、全局越限情况做判断
""".rstrip()

_STAGE_ROLES_SECTION = """
────────────────────────────────────────
## 当前角色分配结果与控制状态

当前 step: {step_idx}
当前 confirmed_stage: {current_stage}

### 当前 roles
{role_lines}
""".rstrip()

_STAGE_CONTEXT_SECTION = """
────────────────────────────────────────
## 工况说明与占位上下文

- scenario: {scenario}
- current_case_label: {current_case_label}
- disturbance_summary: {disturbance_summary}
""".rstrip()

_STAGE_GLOBAL_SECTION = """
────────────────────────────────────────
## 全局电压摘要

- 节点数: {n_agents}
- 电压下限: {v_lower:.3f}
- 电压上限: {v_upper:.3f}
- 当前最小 vm_pu: {min_vm_pu}
- 当前最大 vm_pu: {max_vm_pu}
- 当前平均 vm_pu: {mean_vm_pu}
- 下越限节点数: {lower_violation_count}
- 上越限节点数: {upper_violation_count}
- 问题节点数: {problem_count}
- 支撑节点数: {support_count}
- 常规节点数: {routine_count}
""".rstrip()

_STAGE_HISTORY_SECTION = """
────────────────────────────────────────
## 全网近期趋势（最近 {history_count} of {history_window} 个已完成控制步）

- 全网最小 vm_pu: {history_min_start} -> {history_min_end}  (变化 {history_min_delta})
- 全网最大 vm_pu: {history_max_start} -> {history_max_end}  (变化 {history_max_delta})
- 全网越限节点数: {history_violations_start} -> {history_violations_end}
- 全网安全覆盖率: {history_safe_coverage}

该摘要是全网水平，不是单个节点轨迹。
""".rstrip()


_STAGE_NODE_BLOCK_TEMPLATE = """
### 节点 {agent_id}
- 当前角色: {role}
- sgen_idx: {agent_idx}    bus_id: {bus_id}
- vm_pu: {vm_pu}    deviation: {deviation}    in_range: {in_range}
- res_sgen p_mw: {p_mw}    res_sgen q_mvar: {q_mvar}
- raw_obs: {raw_obs}
- neighbor_summary: {neighbor_summary}
- control_hint: {control_hint}
""".rstrip()

_STAGE_PROMPT_FOOTER = """
────────────────────────────────────────
## 工况判定规则

1. roles、当前全网电压和近期趋势都必须纳入判断；问题节点数不是唯一规则。
2. 即使当前尚未越限，若近 20 步全网最小电压持续下降并靠近下界，或最大电压持续上升并靠近上界，应至少考虑 `redistribution`。
3. 若越限节点数增加，或安全覆盖率下降，同时最弱点继续恶化，应优先考虑 `stabilization`。
4. 只有当前合规且近 20 步稳定，没有持续向边界靠近的趋势时，才考虑降回 `balanced`。
5. 若历史尚不足 20 步，结合已提供的短历史与当前电压谨慎判断。

""".strip()

# reasoning 要求（当前关闭，仅保留备查）：
# - 必须引用一个近期趋势字段和一个当前电压或角色事实。
# - reasoning 用中文一句话简洁说明.


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def _fmt_float(value: float) -> str:
    if math.isnan(value):
        return "nan"
    return f"{value:.4f}"


def _count_roles(roles: dict[str, Role]) -> tuple[int, int, int]:
    problem_count = sum(role == Role.PROBLEM for role in roles.values())
    support_count = sum(role == Role.SUPPORT for role in roles.values())
    routine_count = sum(role == Role.ROUTINE for role in roles.values())
    return problem_count, support_count, routine_count


def _format_roles_section(
    step_idx: int,
    current_stage: str,
    roles: dict[str, Role],
) -> str:
    role_lines = "\n".join(
        f"- {agent_id}: {role.value}" for agent_id, role in sorted(roles.items())
    )
    return _STAGE_ROLES_SECTION.format(
        step_idx=step_idx,
        current_stage=current_stage,
        role_lines=role_lines or "角色未知，依据已知情况判断",
    )


def _format_context_section(llm_manager: MapdnLLMManager) -> str:
    env = llm_manager.parent_env
    context_getter = getattr(env, "get_stage_prompt_context", None)
    context = context_getter() if callable(context_getter) else {}
    return _STAGE_CONTEXT_SECTION.format(
        scenario=context.get("scenario", ""),
        current_case_label=context.get("current_case_label", ""),
        disturbance_summary=context.get("disturbance_summary", ""),
    )


def _format_history_section(llm_manager: MapdnLLMManager) -> str:
    env = llm_manager.parent_env
    context_getter = getattr(env, "get_stage_prompt_context", None)
    context = context_getter() if callable(context_getter) else {}
    defaults = {
        "history_count": "0",
        "history_window": "20",
        "history_min_start": "n_a",
        "history_min_end": "n_a",
        "history_min_delta": "n_a",
        "history_max_start": "n_a",
        "history_max_end": "n_a",
        "history_max_delta": "n_a",
        "history_violations_start": "n_a",
        "history_violations_end": "n_a",
        "history_safe_coverage": "n_a",
    }
    return _STAGE_HISTORY_SECTION.format(**(defaults | context))


def _format_global_section(
    llm_manager: MapdnLLMManager,
    roles: dict[str, Role],
) -> str:
    pg = getattr(llm_manager.real_env, "powergrid", None)
    res_bus = getattr(pg, "res_bus", None)
    vm_values = []
    if res_bus is not None and "vm_pu" in res_bus:
        vm_values = [_safe_float(v) for v in res_bus["vm_pu"].tolist()]
        vm_values = [v for v in vm_values if not math.isnan(v)]
    env_args = llm_manager.parent_env.env.args
    v_lower = _safe_float(getattr(env_args, "v_lower", 0.95))
    v_upper = _safe_float(getattr(env_args, "v_upper", 1.05))
    if vm_values:
        min_vm_pu = min(vm_values)
        max_vm_pu = max(vm_values)
        mean_vm_pu = sum(vm_values) / len(vm_values)
        lower_violation_count = sum(v < v_lower for v in vm_values)
        upper_violation_count = sum(v > v_upper for v in vm_values)
    else:
        min_vm_pu = float("nan")
        max_vm_pu = float("nan")
        mean_vm_pu = float("nan")
        lower_violation_count = 0
        upper_violation_count = 0
    problem_count, support_count, routine_count = _count_roles(roles)
    return _STAGE_GLOBAL_SECTION.format(
        n_agents=llm_manager.parent_env.n_agents,
        v_lower=v_lower,
        v_upper=v_upper,
        min_vm_pu=_fmt_float(min_vm_pu),
        max_vm_pu=_fmt_float(max_vm_pu),
        mean_vm_pu=_fmt_float(mean_vm_pu),
        lower_violation_count=lower_violation_count,
        upper_violation_count=upper_violation_count,
        problem_count=problem_count,
        support_count=support_count,
        routine_count=routine_count,
    )


def _read_res_sgen_value(llm_manager: MapdnLLMManager, idx: int, field: str) -> float:
    try:
        pg = llm_manager.real_env.powergrid  # type: ignore[attr-defined]
        return _safe_float(pg.res_sgen.iloc[idx][field])
    except Exception:
        return float("nan")


def _format_node_section(
    llm_manager: MapdnLLMManager,
    roles: dict[str, Role],
    obses: list[np.ndarray] | None,
) -> str:
    agents = list(llm_manager.parent_env.agents)
    obses = obses or [np.array([]) for _ in agents]
    blocks: list[str] = []
    for agent_idx, (agent_id, obs) in enumerate(zip(agents, obses)):
        bus_id, vm_pu = llm_manager._read_sgen_voltage(agent_idx)
        deviation = vm_pu - 1.0 if not math.isnan(vm_pu) else float("nan")
        role = roles.get(agent_id, Role.ROUTINE)
        blocks.append(
            _STAGE_NODE_BLOCK_TEMPLATE.format(
                agent_id=agent_id,
                role=role.value,
                agent_idx=agent_idx,
                bus_id=bus_id,
                vm_pu=_fmt_float(vm_pu),
                deviation=_fmt_float(deviation),
                in_range="True" if 0.95 <= vm_pu <= 1.05 else "False",
                p_mw=_fmt_float(_read_res_sgen_value(llm_manager, agent_idx, "p_mw")),
                q_mvar=_fmt_float(_read_res_sgen_value(llm_manager, agent_idx, "q_mvar")),
                raw_obs=[round(float(x), 4) for x in np.asarray(obs).flatten().tolist()],
                neighbor_summary="",
                control_hint="",
            )
        )
    return "────────────────────────────────────────\n## 当前节点快照\n\n" + "\n\n".join(blocks)


def build_stage_switch_prompt(
    *,
    step_idx: int,
    current_stage: str,
    roles: dict[str, Role],
    llm_manager: MapdnLLMManager,
    obses: list[np.ndarray] | None = None,
) -> str:
    sections = [
        _STAGE_PROMPT_HEADER,
        _format_roles_section(step_idx, current_stage, roles),
        _format_context_section(llm_manager),
        _format_history_section(llm_manager),
        _format_global_section(llm_manager, roles),
        _STAGE_PROMPT_FOOTER,
    ]
    return "\n\n".join(sections)
