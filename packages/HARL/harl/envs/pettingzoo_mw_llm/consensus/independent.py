"""同一 LLM 模型的多 walker 独立提案与确定性投票。"""

from __future__ import annotations

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from harl.common.llm_role import LLMConfig, build_client
from harl.envs.pettingzoo_mw_llm.llm.manager import PettingZooMWLLMManager

STAGES = ("balanced", "redistribution", "stabilization")
TIE_PRIORITY = {"balanced": 0, "redistribution": 1, "stabilization": 2}


@dataclass(frozen=True)
class IndependentConsensusOutput:
    target_stage: str
    proposals: dict[str, str]
    reasoning: dict[str, str]
    tokens: int
    time_sec: float
    prompt: str
    response_raw: str


class IndependentMWConsensusScheduler:
    """各 walker 独立调用同一模型；全局 stage 只由规则投票决定。"""

    def __init__(self, cfg: LLMConfig, manager: PettingZooMWLLMManager) -> None:
        self.client, self.cfg = build_client(cfg)
        self.manager = manager

    def select(self, step_idx: int, obses: list[np.ndarray]) -> IndependentConsensusOutput:
        agents = list(self.manager.parent_env.agents)
        prompts = [self._prompt(agent, index, np.asarray(obs), step_idx) for index, (agent, obs) in enumerate(zip(agents, obses))]
        started = perf_counter()
        with ThreadPoolExecutor(max_workers=len(agents)) as pool:
            answers = list(pool.map(self._ask, prompts))
        proposals = {agent: answer[0] for agent, answer in zip(agents, answers) if answer[0] is not None}
        if not proposals:
            raise RuntimeError("所有 consensus proposal 调用失败")
        counts = Counter(proposals.values())
        return IndependentConsensusOutput(
            target_stage=max(STAGES, key=lambda stage: (counts[stage], TIE_PRIORITY[stage])),
            proposals=proposals,
            reasoning={agent: answer[1] for agent, answer in zip(agents, answers)},
            tokens=sum(answer[2] for answer in answers),
            time_sec=perf_counter() - started,
            prompt=json.dumps(dict(zip(agents, prompts)), ensure_ascii=False),
            response_raw=json.dumps(dict(zip(agents, (answer[3] for answer in answers))), ensure_ascii=False),
        )

    def _prompt(self, agent: str, index: int, obs: np.ndarray, step_idx: int) -> str:
        package = self.manager._snapshot_package()
        snap = self.manager._snapshot_walker(agent, index, self.manager.parent_env.n_agents, obs, package)
        topo, dynamics = snap.topology, snap.dynamics
        return (
            f"你是 {agent} 的局部策略提案器。step={step_idx}。"
            f"共享 package_angle={package.angle:+.3f}。"
            f"局部 hull_angle={dynamics.hull_angle:+.3f}, vx={dynamics.vel_x:+.3f}, "
            f"vy={dynamics.vel_y:+.3f}, fallen={dynamics.is_fallen}, "
            f"coverage={topo.support_coverage:.2f}, slope={topo.local_slope:+.3f}。"
            "稳定（姿态与包裹平稳、支撑正常）选 balanced；"
            "有轻微不稳（倾角偏大、支撑变差或局部风险）选 redistribution；"
            "特别不稳（跌倒、明显脱离支撑、多个严重风险）选 stabilization。"
            "仅依据自己的局部状态选择，不替其他 walker 决策。"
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
            match = re.search(r"\b(balanced|redistribution|stabilization)\b", raw.lower())
            if match is None:
                raise ValueError("未返回合法 stage")
            usage = getattr(response, "usage", None)
            return match.group(1), "", int(getattr(usage, "total_tokens", 0) or 0), raw
        except Exception as exc:
            return None, f"failed: {type(exc).__name__}: {exc}", 0, raw
