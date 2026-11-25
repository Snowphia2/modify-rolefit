"""LLM决策协议、逐路口隔离与真实21路口传感范围检查。"""

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from mmarl.framework.core.configs.env_id import SumoInterfaceFactory
from mmarl_custom.customized_envs.sumo_ingolstadt21.exp_config import Ingolstadt21DTDEEnvConfig
from mmarl_custom.decision.llm import parse_phase
from mmarl_custom.envs.sumo.llm_decision import NetworkLLMRuntime


@pytest.mark.parametrize('text', ['{"phase_id": true, "reason":"x"}', '{"phase_id":3,"reason":"x"}',
    '{"phase_id":1,"phase_id":0,"reason":"x"}', '{"phase_id":0,"reason":"x","extra":1}',
    '```json\n{"phase_id":0,"reason":"x"}\n```'])
def test_invalid_or_ambiguous_actions_are_rejected(text: str) -> None:
    with pytest.raises(ValueError):
        parse_phase(text, [0, 1])


class FakeClient:
    def __init__(self):
        self.payloads: list[dict[str, Any]] = []

    def complete(self, system, payload):
        self.payloads.append(payload)
        if payload['signal_id'] == 'gneJ143':
            return '{"phase_id":999,"reason":"invalid on purpose"}', {}
        return '{"phase_id":'+str(payload['legal_phase_ids'][-1])+',"reason":"test only"}', {}


def test_real_network_inputs_and_isolated_failure(tmp_path: Path) -> None:
    env: Any = SumoInterfaceFactory().create_env(Ingolstadt21DTDEEnvConfig(num_seconds=20, sumo_warnings=False))
    runtime = None
    try:
        _, _, available = env.reset()
        available = cast(list[np.ndarray], available)
        client = FakeClient()
        runtime = NetworkLLMRuntime(env, tmp_path, client, max_requests=42)
        actions = np.zeros(21, dtype=np.int64)
        modified = runtime.before_step(actions, available)
        assert len(client.payloads) == 21
        assert set(p['signal_id'] for p in client.payloads) == set(env.agents)
        assert {len(p['legal_phase_ids']) for p in client.payloads} == {2, 3, 4}
        j16 = next(p for p in client.payloads if p['signal_id']=='gneJ143')
        assert '10425609#0_1' in j16['measured_lanes']
        assert '10425609#1_1' in j16['measured_lanes']
        assert max(len(p['measured_lanes']) for p in client.payloads) < 150
        for i, payload in enumerate(sorted(client.payloads, key=lambda p: env.agents.index(p['signal_id']))):
            assert payload['forecasts'] is None and not payload['future_demand_provided']
            assert 'nodes' not in payload
            if payload['signal_id'] == 'gneJ143':
                assert modified[i] == actions[i]
            else:
                assert modified[i] == payload['legal_phase_ids'][-1]
        env.step(list(modified.reshape(-1, 1)))
        runtime.before_step(actions, available)
        summary = runtime.close()
        runtime = None
        assert summary['requests'] == 42 and summary['successes'] == 40 and summary['failures'] == 2
        assert all(v['requests'] == 2 for v in summary['per_intersection'].values())
    finally:
        if runtime is not None:
            runtime.close()
        env.close()
