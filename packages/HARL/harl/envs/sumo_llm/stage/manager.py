from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from harl.common.llm_role import LLMConfig, Role, ask_stage_switch, build_client
from harl.envs.sumo_llm.llm.sumo_llm_manager import PettingZooSumoLLMManager


@dataclass
class StageSelectorOutput:
    """target_stage"""

    target_stage: str
    reasoning: str = ''
    tokens: int = -1
    time_sec: float = -1.0
    prompt: str = ''
    response_raw: str = ''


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
    mode = 'llm'

    def __init__(self, cfg: LLMConfig, llm_manager: PettingZooSumoLLMManager) -> None:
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
        log_path = os.environ.get('STAGE_SWITCH_LLM_LOG_PATH')
        if not log_path:
            return
        payload = {
            'step': step_idx,
            'current_stage': current_stage,
            'roles': {agent_id: role.value for agent_id, role in sorted(roles.items())},
            'target_stage': result.stage.value,
            'reasoning': result.reasoning,
            'tokens': result.tokens,
            'time_sec': result.time_sec,
            'prompt': result.prompt,
            'response_raw': result.response_raw,
        }
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(payload, ensure_ascii=False) + '\n')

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
        # 策略 LLM 只输出 target_stage；reasoning 输出约束暂时关闭。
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
        problem_nodes = {
            agent_id for agent_id, role in roles.items() if role == Role.PROBLEM
        }
        if len(problem_nodes) == 0:
            target_stage = "balanced"
        elif len(problem_nodes) <= 2:
            target_stage = "redistribution"
        else:
            target_stage = "stabilization"
        return StageSelectorOutput(
            target_stage=target_stage,
            reasoning=(
                "人工规则：问题节点="
                f"{sorted(problem_nodes)}，因此选择 {target_stage}"
            ),
        )


def build_sumo_stage_selector(
    llm_manager: PettingZooSumoLLMManager,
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
You are a senior reviewer specializing in urban traffic control strategies. Below are the state snapshot of all signalized junctions within the current SUMO road network, the current role assignment results, and the confirmed_stage adopted by the controller.
Your task is to evaluate for the controller: which policy model (target_stage) is more suitable to continue deploying at the current moment.

────────────────────────────────────────
## Task Specifications (Multi-intersection Signal Control in SUMO)

The system currently only allows three policy stages:
- balanced: Normal policy. Used for overall normal, low traffic pressure, few or no problem intersections.
- redistribution: Moderate policy. Used for traffic pressure starting to rise, with few problem intersections and still localized impact.
- stabilization: Advanced policy. Used for many problem intersections, congestion starting to spread, and stronger coordination control required.

Responsibility Boundary:
- You only need to output `target_stage`
- Whether to actually execute the switch is determined by the external controller
- Do not redefine roles, only provide stage suggestions based on the provided roles and traffic state
""".rstrip()

_STAGE_ROLES_SECTION = """
────────────────────────────────────────
## Current Role Assignment Results and Controller State

Current step: {step_idx}
Current confirmed_stage: {current_stage}

### Current roles
{role_lines}
""".rstrip()

_STAGE_NETWORK_INTRO = """
────────────────────────────────────────
## Current Snapshot of All Intersections
""".rstrip()

_STAGE_NODE_BLOCK_TEMPLATE = """
### Node {node_id}
- Current role: {role}
- Average density of node: {mean_density:.3f}    Average queue of node: {mean_queue:.3f}
""".rstrip()

_STAGE_SUMMARY_SECTION = """
────────────────────────────────────────
## Global Summary (for stage decision reference)

- Problem node count: {problem_count}
- Support node count: {support_count}
- Routine node count: {routine_count}
- Global average density of incoming lanes: {global_mean_density:.3f}
- Global average queue of incoming lanes: {global_mean_queue:.3f}
- Number of high density nodes (average density >= 0.60): {high_density_count}
- Number of high queue nodes (average queue >= 0.50): {high_queue_count}
""".rstrip()

_STAGE_PROMPT_FOOTER = """
────────────────────────────────────────
## Workload Assessment Rules (Strictly evaluate according to the following rules)

Core Rules:
1. First, use the roles distribution as the first judgment basis, do not simply judge as `balanced` just because the global average density/queue is low
2. If the number of problem nodes is 1~2, or even though the number of problem nodes is not many but the number of support nodes has reached 2 or more, it means that the system has already出现局部异常或局部承压，默认输出 `redistribution`
3. If the number of problem nodes >= 3, or the total number of problem nodes and support nodes is较多（例如 >= 4）并呈扩散迹象，默认输出 `stabilization`
4. If agent 5 is judged as a `problem node`, directly output `stabilization`

Additional Understanding:
- `balanced` = Normal policy, facing overall normal workload
- `redistribution` = Moderate policy, facing traffic increase or local abnormal already occurred, but the problem is still localized
- `stabilization` = Advanced policy, facing multi-point congestion, higher risk of spread

Special Reminders:
- When seeing 1~2 problem nodes, do not simply maintain `balanced` just because the global average density/queue is low
- If agent 5 is judged as a problem node, it should be regarded as a key abnormal point, and priority should be given to转向 `stabilization`
- When seeing multiple support nodes surrounding a few abnormal points, it should be understood that the system is under pressure, and it is usually closer to `redistribution` than `balanced`

""".strip()



_NO_ROLE_STAGE_PROMPT_FOOTER = """
────────────────────────────────────────
## Workload Assessment Rules (No roles assigned)

No roles assigned, decide the policy based on the current situation.

# reasoning must reference the density or queue fields that have appeared in the prompt, and use a concise one-sentence explanation in Chinese.
""".strip()




def _format_stage_roles_section(
    step_idx: int,
    current_stage: str,
    roles: dict[str, Role],
) -> str:
    role_lines = '\n'.join(
        f'- {agent_id}: {role.value}' for agent_id, role in sorted(roles.items())
    )
    return _STAGE_ROLES_SECTION.format(
        step_idx=step_idx,
        current_stage=current_stage,
        role_lines=role_lines or 'No roles assigned, decide the policy based on the current situation',
    )


def _format_stage_node_section(
    llm_manager: PettingZooSumoLLMManager,
    roles: dict[str, Role],
    obses: list[np.ndarray] | None,
) -> tuple[str, dict[str, float]]:
    agents = list(llm_manager.parent_env.agents)
    if obses is None:
        obses = [np.zeros(0, dtype=np.float32) for _ in agents]

    blocks: list[str] = []
    all_mean_density: list[float] = []
    all_mean_queue: list[float] = []
    high_density_count = 0
    high_queue_count = 0

    for agent_id, obs in zip(agents, obses):
        snap = llm_manager._snapshot_node(agent_id, np.asarray(obs))
        mean_density = float(np.mean(snap.lane_density)) if snap.lane_density else 0.0
        mean_queue = float(np.mean(snap.lane_queue)) if snap.lane_queue else 0.0
        all_mean_density.append(mean_density)
        all_mean_queue.append(mean_queue)
        if mean_density >= 0.60:
            high_density_count += 1
        if mean_queue >= 0.50:
            high_queue_count += 1
        blocks.append(
            _STAGE_NODE_BLOCK_TEMPLATE.format(
                node_id=snap.node_id,
                role=roles.get(agent_id, Role.ROUTINE).value,
                num_green_phases=snap.num_green_phases,
                current_phase=snap.current_phase,
                n_in=len(snap.incoming_lanes),
                n_out=len(snap.outgoing_lanes),
                incoming_lane_lengths=[round(x, 1) for x in snap.incoming_lane_lengths],
                outgoing_lane_lengths=[round(x, 1) for x in snap.outgoing_lane_lengths],
                lane_density=[round(x, 3) for x in snap.lane_density],
                lane_queue=[round(x, 3) for x in snap.lane_queue],
                mean_density=mean_density,
                mean_queue=mean_queue,
                raw_obs=[round(float(x), 3) for x in np.asarray(obs).flatten()],
            )
        )

    summary = {
        'global_mean_density': float(np.mean(all_mean_density)) if all_mean_density else 0.0,
        'global_mean_queue': float(np.mean(all_mean_queue)) if all_mean_queue else 0.0,
        'high_density_count': float(high_density_count),
        'high_queue_count': float(high_queue_count),
    }
    return f'{_STAGE_NETWORK_INTRO}\n' + '\n\n'.join(blocks), summary


def _format_stage_summary_section(
    roles: dict[str, Role],
    metrics: dict[str, float],
) -> str:
    problem_count = sum(1 for role in roles.values() if role == Role.PROBLEM)
    support_count = sum(1 for role in roles.values() if role == Role.SUPPORT)
    routine_count = sum(1 for role in roles.values() if role == Role.ROUTINE)
    return _STAGE_SUMMARY_SECTION.format(
        problem_count=problem_count,
        support_count=support_count,
        routine_count=routine_count,
        global_mean_density=metrics['global_mean_density'],
        global_mean_queue=metrics['global_mean_queue'],
        high_density_count=int(metrics['high_density_count']),
        high_queue_count=int(metrics['high_queue_count']),
    )


def build_stage_switch_prompt(
    step_idx: int,
    current_stage: str,
    roles: dict[str, Role],
    llm_manager: PettingZooSumoLLMManager,
    obses: list[np.ndarray] | None = None,
) -> str:
    header = _STAGE_PROMPT_HEADER
    roles_section = _format_stage_roles_section(step_idx, current_stage, roles)
    node_section, metrics = _format_stage_node_section(llm_manager, roles, obses)
    summary_section = _format_stage_summary_section(roles, metrics)
    footer = _STAGE_PROMPT_FOOTER if roles else _NO_ROLE_STAGE_PROMPT_FOOTER
    return (
        f'{header}\n\n'
        f'{roles_section}\n\n'
        f'{node_section}\n\n'
        f'{summary_section}\n\n'
        f'{footer}'
    )
