"""统一LLM在全网逐路口决策；结构化输出校验失败只回退该路口的IPPO动作。"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from mmarl_custom.decision.llm import ChatClient, LocalLLMDecision, SYSTEM
from .llm_observation import LocalTrafficObserver


class NetworkLLMRuntime:
    def __init__(self, env: Any, output: Path, client: ChatClient, *, max_requests: int,
                 decision_start_s: float = 0, workers: int = 4):
        if max_requests < len(env.agents) or decision_start_s < 0 or workers < 1:
            raise ValueError('Require a full-network request budget, valid start and positive workers')
        self.env, self.output, self.client = env, output, client
        self.observer = LocalTrafficObserver(env)
        self.controllers = {signal: LocalLLMDecision(client) for signal in env.agents}
        self.max_requests, self.start = max_requests, decision_start_s
        self.requests = self.successes = self.failures = self.overrides = self.steps = 0
        self.by_node = {s: dict(requests=0, successes=0, failures=0, overrides=0) for s in env.agents}
        self.usage = dict(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.stream = (output / 'llm_decisions.jsonl').open('w')
        settings = getattr(client, 'settings', None)
        contract = dict(scope='all21_independent_LLM_decisions', signals=env.agents, shared_prompt=SYSTEM,
            decision_start_s=decision_start_s, max_requests=max_requests,
            settings=asdict(settings) if settings is not None else None,
            per_intersection_business_rules=False, independent_requests=True, cross_node_dynamic_state=False,
            local_sensor_scope='within 300m upstream path distance or previous signal, immediate exits, covered due source pending',
            pending_assignment='first controlled movement on already assigned route; no future departure schedule',
            extra_information_vs_original_IPPO=True, future_demand_input=False,
            physical_forecasts_in_this_version=False, fallback='same-node IPPO proposal',
            legal_phase_meaning='derived automatically from each SUMO traffic light links and green phases')
        (output / 'llm_information_contract.json').write_text(json.dumps(contract, indent=2))

    def before_step(self, actions: np.ndarray, available: list[np.ndarray]) -> np.ndarray:
        shape = actions.shape
        proposals = np.asarray(actions).reshape(-1).astype(int).tolist()
        states = self.observer.sample(proposals, available)
        if self.env.root_env.sim_step-self.env.config.begin_time < self.start:
            return actions.copy()
        if self.requests+len(states) > self.max_requests:
            raise RuntimeError('LLM request budget exhausted before full-network frame; refusing partial coverage')
        started = perf_counter()
        futures = [self.pool.submit(self.controllers[s['signal_id']].choose, s) for s in states]
        self.requests += len(states)
        selected, records = proposals.copy(), []
        frame_successes = 0
        for i, (state, future) in enumerate(zip(states, futures, strict=True)):
            counts = self.by_node[state['signal_id']]
            counts['requests'] += 1
            try:
                result = future.result()
                selected[i] = result['phase_id']
                self.successes += 1
                counts['successes'] += 1
                frame_successes += 1
                for key in self.usage:
                    self.usage[key] += int(result.get('usage', {}).get(key, 0))
                record = dict(status='llm_success', **result)
            except Exception as error:
                self.failures += 1
                counts['failures'] += 1
                record = dict(status='ippo_fallback', error_type=type(error).__name__,
                              error=str(error) if isinstance(error, (RuntimeError, ValueError)) else 'Transport or provider error')
            changed = selected[i] != proposals[i]
            counts['overrides'] += changed
            self.overrides += changed
            records.append(dict(input=state, ippo_action=proposals[i], selected_action=selected[i], **record))
        self.stream.write(json.dumps(dict(time_s=self.env.root_env.sim_step, nodes=records,
                                         wall_seconds=perf_counter()-started), allow_nan=False)+'\n')
        self.stream.flush()
        self.steps += 1
        if frame_successes == 0:
            raise RuntimeError('All LLM requests failed; no valid LLM control was demonstrated')
        return np.asarray(selected, dtype=actions.dtype).reshape(shape)

    def close(self) -> dict[str, Any]:
        self.pool.shutdown(wait=True)
        self.stream.close()
        result = dict(mode='llm', scope='all_intersections_independent', intersections=len(self.by_node),
            requests=self.requests, successes=self.successes, failures=self.failures, overrides=self.overrides,
            decision_frames=self.steps, per_intersection=self.by_node, token_usage=self.usage,
            token_usage_scope='successfully parsed responses; failures may consume additional tokens',
            actor_updated=False, physical_models_trained=False, physical_forecasts_used=False)
        (self.output / 'llm_summary.json').write_text(json.dumps(result, indent=2))
        return result
