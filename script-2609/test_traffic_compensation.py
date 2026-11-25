"""冻结补偿器：延迟信息边界、真实API标识、失败回退和合法动作。"""

from dataclasses import asdict
from typing import Any, cast

import numpy as np
import pytest

from mmarl_custom.world_models.prediction import TrajectoryPrediction
from mmarl_custom.world_models.traffic_compensation import (
    CompensationConfig, DelayedTelemetry, TrafficCompensator,
)


class FakeClient:
    def __init__(self, fail: bool = False, negative: bool = False):
        self.fail, self.negative = fail, negative
        self.requests = []

    def predict(self, model, request):
        self.requests.append(asdict(request))
        if self.fail:
            raise TimeoutError('test timeout')
        return TrajectoryPrediction(model=model, future_times=request.future_times,
                    predicted_states=[[-1.] if self.negative else [20.] for _ in request.future_times],
                    trained_or_finetuned=False, supports_action_intervention=False, parameter_count=123, inference_seconds=0, load_seconds=0)


def prepared(client: FakeClient) -> TrafficCompensator:
    controller = TrafficCompensator(CompensationConfig(), cast(Any, client))
    controller.observe([(float(t), float(t/10)) for t in range(0, 80, 10)])
    return controller


@pytest.mark.parametrize('delay_s', [30, 60])
def test_delayed_messages_never_expose_current_value(delay_s):
    delay = DelayedTelemetry(delay_s)
    delay.publish(0, 5)
    delay.publish(10, 999)
    assert delay.release(delay_s - 1) == []
    assert delay.release(delay_s) == [(0, 5)]
    assert delay.release(delay_s + 9) == []
    assert delay.release(delay_s + 10) == [(10, 999)]


def test_api_estimate_modifies_action_and_uses_only_delivered_history():
    client = FakeClient()
    controller = prepared(client)
    action, event = controller.choose(100, 0, 0, np.ones(4))
    assert action == 2 and event['status'] == 'api_success' and event['override']
    assert client.requests[0]['context_states'][-1] == [7.]
    assert client.requests[0]['future_times'][0] > client.requests[0]['context_times'][-1]
    assert controller.successful_calls == 1
    controller.choose(110, 0, 100, np.ones(4))
    assert len(client.requests) == 1


@pytest.mark.parametrize('client', [FakeClient(fail=True), FakeClient(negative=True)])
def test_failures_are_visible_and_fall_back_to_old_value(client):
    controller = prepared(client)
    action, event = controller.choose(100, 0, 0, np.ones(4))
    assert action == 0  # latest value7 < threshold8; failed prediction20 must not be used
    assert event['status'] == 'api_failure_persistence_fallback'
    assert controller.successful_calls == 0 and controller.failed_calls == 1


def test_local_service_and_action_mask_prevent_override():
    controller = prepared(FakeClient())
    assert controller.choose(100, 0, 80, np.ones(4))[0] == 0
    assert controller.choose(110, 0, 0, np.array([1, 1, 0, 1]))[0] == 0


def test_constant_context_skips_api_without_faking_success():
    client = FakeClient()
    controller = TrafficCompensator(CompensationConfig(), cast(Any, client))
    controller.observe([(float(t), 20.) for t in range(0, 80, 10)])
    action, event = controller.choose(100, 0, 0, np.ones(4))
    assert action == 2
    assert 'fallback' in event['status']
    assert client.requests == [] and controller.successful_calls == 0
