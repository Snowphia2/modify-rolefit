"""论文式统一协同调度：一条 LLM 调用提出 N 个 stage，再确定性投票。"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass

import numpy as np

from harl.common.llm_role import LLMConfig, build_client
from harl.envs.pettingzoo_mw_llm.llm.manager import (
    PettingZooMWLLMManager,
    _build_terrain_summary,
)

_STAGES = ("balanced", "redistribution", "stabilization")
_TIE_PRIORITY = {"balanced": 0, "redistribution": 1, "stabilization": 2}


@dataclass(frozen=True)
class ConsensusScheduleOutput:
    """单 LLM 提案及规则聚合后的统一调度结果。"""

    target_stage: str
    proposals: dict[str, str]
    reasoning: dict[str, str]
    votes: dict[str, int]
    tokens: int
    time_sec: float
    prompt: str
    response_raw: str


class MWConsensusScheduler:
    """一条 LLM 调用生成所有 walker 的提案，随后多数投票决定统一 stage。"""

    def __init__(self, cfg: LLMConfig, llm_manager: PettingZooMWLLMManager) -> None:
        self.client, self.cfg = build_client(cfg)
        self.llm_manager = llm_manager

    def select_target_stage(
        self,
        step_idx: int,
        obses: list[np.ndarray],
    ) -> ConsensusScheduleOutput:
        agents = list(self.llm_manager.parent_env.agents)
        prompt = self._build_prompt(agents, obses, step_idx)
        started = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.cfg.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        elapsed = time.perf_counter() - started
        raw = response.choices[0].message.content or ""
        parsed = self._parse(raw, agents)
        proposals = parsed["proposals"]
        votes = dict(Counter(proposals.values()))
        target_stage = self._vote(proposals)
        usage = getattr(response, "usage", None)
        tokens = int(getattr(usage, "total_tokens", -1) or -1)
        return ConsensusScheduleOutput(
            target_stage=target_stage,
            proposals=proposals,
            reasoning=parsed["reasoning"],
            votes=votes,
            tokens=tokens,
            time_sec=elapsed,
            prompt=prompt,
            response_raw=raw,
        )

    @staticmethod
    def _vote(proposals: dict[str, str]) -> str:
        counts = Counter(proposals.values())
        return max(_STAGES, key=lambda stage: (counts[stage], _TIE_PRIORITY[stage]))

    def _build_prompt(
        self,
        agents: list[str],
        obses: list[np.ndarray],
        step_idx: int,
    ) -> str:
        package = self.llm_manager._snapshot_package()
        terrain = _build_terrain_summary(self.llm_manager.real_env)
        lines = [
            "你是 MultiWalker 的统一协同调度器。一次调用中，请分别为每个 walker 提出策略 stage。",
            "随后外部系统会用多数投票生成唯一的全局策略；你不能直接输出最终全局策略。",
            f"当前 step={step_idx}，walker 数量={len(agents)}。",
            "stage 含义：balanced=稳定；redistribution=一个主要问题；stabilization=两个及以上问题或高风险。",
            f"地形：长度={terrain.total_length:.2f}，高度范围=[{terrain.min_height:.2f},{terrain.max_height:.2f}]。",
            f"包裹：x={package.pos_x:.2f}，y={package.pos_y:.2f}，angle={package.angle:+.3f}，length={package.length:.2f}。",
            "\n各 walker 的局部物理状态：",
        ]
        for index, (agent, obs) in enumerate(zip(agents, obses)):
            snap = self.llm_manager._snapshot_walker(
                agent, index, len(agents), np.asarray(obs), package
            )
            topo, dynamics = snap.topology, snap.dynamics
            lines.append(
                f"- {agent}: hull_angle={dynamics.hull_angle:+.3f}, "
                f"vx={dynamics.vel_x:+.3f}, vy={dynamics.vel_y:+.3f}, "
                f"fallen={dynamics.is_fallen}, coverage={topo.support_coverage:.2f}, "
                f"left_margin={topo.pkg_left_margin:+.2f}, right_margin={topo.pkg_right_margin:+.2f}, "
                f"slope={topo.local_slope:+.3f}, bumpiness={topo.bumpiness:.3f}"
            )
        lines.extend(
            [
                "\n严格输出 JSON，不能有 Markdown 或其他文本：",
                '{"proposals":{"walker_0":"balanced"},"reasoning":{"walker_0":"简短依据"}}',
                "proposals 必须覆盖每个给出的 walker；值只能是 balanced、redistribution、stabilization。",
            ]
        )
        return "\n".join(lines)

    @staticmethod
    def _parse(raw: str, agents: list[str]) -> dict[str, dict[str, str]]:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("统一协同调度 LLM 未返回合法 JSON") from exc
        raw_proposals = payload.get("proposals", {})
        if not isinstance(raw_proposals, dict):
            raise ValueError("统一协同调度 LLM 的 proposals 必须是对象")
        proposals = {agent: raw_proposals.get(agent) for agent in agents}
        if any(stage not in _STAGES for stage in proposals.values()):
            raise ValueError("统一协同调度 LLM 的 stage 缺失或不合法")
        raw_reasoning = payload.get("reasoning", {})
        reasoning = (
            {agent: str(raw_reasoning.get(agent, "")) for agent in agents}
            if isinstance(raw_reasoning, dict)
            else {agent: "" for agent in agents}
        )
        return {"proposals": proposals, "reasoning": reasoning}
