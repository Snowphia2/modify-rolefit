from __future__ import annotations
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from harl.common.llm_role import LLMConfig, build_client
from harl.envs.mapdn_llm.mapdn_llm_manager import MapdnLLMManager

STAGES = ("balanced", "redistribution", "stabilization")

@dataclass(frozen=True)
class IndependentMapdnConsensusOutput:
    target_stage: str
    proposals: dict[str, str]
    reasoning: dict[str, str]
    tokens: int
    time_sec: float
    prompt: str
    response_raw: str

class IndependentMapdnConsensusScheduler:
    def __init__(self, cfg: LLMConfig, manager: MapdnLLMManager) -> None:
        self.client, self.cfg, self.manager = build_client(cfg)[0], cfg, manager

    def select(self, step_idx: int, obses: list[np.ndarray]) -> IndependentMapdnConsensusOutput:
        agents = list(self.manager.parent_env.agents)
        prompts = [self._prompt(agent, i, np.asarray(obs), step_idx) for i, (agent, obs) in enumerate(zip(agents, obses))]
        started = perf_counter()
        with ThreadPoolExecutor(max_workers=len(agents)) as pool:
            answers = list(pool.map(self._ask, prompts))
        proposals = {agent: answer[0] for agent, answer in zip(agents, answers) if answer[0] is not None}
        if not proposals:
            raise RuntimeError("所有 MAPDN consensus proposal 调用失败")
        counts = Counter(proposals.values())
        return IndependentMapdnConsensusOutput(max(STAGES, key=lambda x: (counts[x], STAGES.index(x))), proposals, {a: x[1] for a, x in zip(agents, answers)}, sum(x[2] for x in answers), perf_counter()-started, json.dumps(dict(zip(agents, prompts)), ensure_ascii=False), json.dumps(dict(zip(agents, (x[3] for x in answers))), ensure_ascii=False))

    def _prompt(self, agent: str, index: int, obs: np.ndarray, step_idx: int) -> str:
        snap = self.manager._snapshot_region(agent, index, self.manager.parent_env.n_agents, step_idx, obs)
        return (f"你是配电网节点 {agent} 的局部策略提案器。step={step_idx}，bus={snap.bus_id}，vm_pu={snap.vm_pu:.4f}，偏差={snap.deviation:+.4f}，合规={snap.in_range}。" "电压稳定且合规选 balanced；接近边界或轻微偏离选 redistribution；越限或严重偏离选 stabilization。仅看本节点。只输出 balanced、redistribution 或 stabilization 之一，不要其他文字。")

    def _ask(self, prompt: str) -> tuple[str|None, str, int, str]:
        raw = ""
        try:
            response = self.client.chat.completions.create(model=self.cfg.model, messages=[{"role": "user", "content": prompt}], temperature=0)
            raw = response.choices[0].message.content or ""
            match = re.search(r"\b(balanced|redistribution|stabilization)\b", raw.lower())
            if match is None:
                raise ValueError("未返回合法 stage")
            usage = getattr(response, "usage", None)
            return match.group(1), "", int(getattr(usage, "total_tokens", 0) or 0), raw
        except Exception as exc:
            return None, f"failed: {type(exc).__name__}: {exc}", 0, raw
