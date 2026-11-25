"""SUMO：每个信号节点独立提出 stage，再以多数投票选全局策略。"""

from __future__ import annotations

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from harl.common.llm_role import LLMConfig, build_client
from harl.envs.sumo_llm.llm.sumo_llm_manager import PettingZooSumoLLMManager

STAGES = ("balanced", "redistribution", "stabilization")
TIE_PRIORITY = {"balanced": 0, "redistribution": 1, "stabilization": 2}


@dataclass(frozen=True)
class IndependentSumoConsensusOutput:
    target_stage: str
    proposals: dict[str, str]
    reasoning: dict[str, str]
    tokens: int
    time_sec: float
    prompt: str
    response_raw: str


class IndependentSumoConsensusScheduler:
    """每个信号节点只看本地状态独立提案，外部规则多数投票。"""

    def __init__(self, cfg: LLMConfig, manager: PettingZooSumoLLMManager) -> None:
        self.client, self.cfg = build_client(cfg)
        self.manager = manager

    def select(self, step_idx: int, obses: list[np.ndarray]) -> IndependentSumoConsensusOutput:
        agents = list(self.manager.parent_env.agents)
        prompts = [
            self._prompt(agent, np.asarray(obs), step_idx)
            for agent, obs in zip(agents, obses)
        ]
        started = perf_counter()
        with ThreadPoolExecutor(max_workers=len(agents)) as pool:
            answers = list(pool.map(self._ask, prompts))
        proposals = {
            agent: answer[0]
            for agent, answer in zip(agents, answers)
            if answer[0] is not None
        }
        if not proposals:
            raise RuntimeError("所有 SUMO consensus proposal 调用失败")
        counts = Counter(proposals.values())
        return IndependentSumoConsensusOutput(
            target_stage=max(STAGES, key=lambda stage: (counts[stage], TIE_PRIORITY[stage])),
            proposals=proposals,
            reasoning={agent: answer[1] for agent, answer in zip(agents, answers)},
            tokens=sum(answer[2] for answer in answers),
            time_sec=perf_counter() - started,
            prompt=json.dumps(dict(zip(agents, prompts)), ensure_ascii=False),
            response_raw=json.dumps(
                dict(zip(agents, (answer[3] for answer in answers))),
                ensure_ascii=False,
            ),
        )

    def _prompt(self, agent: str, obs: np.ndarray, step_idx: int) -> str:
        snapshot = self.manager._snapshot_node(agent, obs)
        density = float(np.mean(snapshot.lane_density)) if snapshot.lane_density else 0.0
        queue = float(np.mean(snapshot.lane_queue)) if snapshot.lane_queue else 0.0
        return (
            f"你是交通路口 {agent} 的局部策略提案器。step={step_idx}。"
            f"当前相位={snapshot.current_phase}，入向车道数={len(snapshot.incoming_lanes)}，"
            f"平均密度={density:.2f}，平均排队={queue:.2f}，"
            f"各车道密度={snapshot.lane_density}，各车道排队={snapshot.lane_queue}。"
            "本地交通稳定、排队和密度都低时选 balanced；"
            "出现局部轻中度拥堵时选 redistribution；"
            "排队或密度严重、多个入向车道高负载时选 stabilization。"
            "只根据本路口状态提案，不替其他路口决策。"
            "只输出一个英文单词：balanced、redistribution 或 stabilization。不要 JSON、理由、标点或其他文字。"
        )

    def _ask(self, prompt: str) -> tuple[str | None, str, int, str]:
        raw = ""
        try:
            response = self.client.chat.completions.create(
                model=self.cfg.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            raw = response.choices[0].message.content or ""
            match = re.search(r"(balanced|redistribution|stabilization)", raw.lower())
            if match is None:
                raise ValueError("未返回合法 stage")
            usage = getattr(response, "usage", None)
            return match.group(1), "", int(getattr(usage, "total_tokens", 0) or 0), raw
        except Exception as exc:
            return None, f"failed: {type(exc).__name__}: {exc}", 0, raw
