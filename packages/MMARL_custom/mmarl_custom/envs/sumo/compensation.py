"""组合传感、延迟、控制与记录；控制器只能收到释放后的消息。"""

from dataclasses import asdict, dataclass, field
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from mmarl_custom.world_models.prediction import NumericDynamicsClient
from mmarl_custom.world_models.traffic_compensation import CompensationConfig, DelayedTelemetry, TrafficCompensator
from .telemetry import SumoApproachSensor, TelemetrySource, TrafficReading


@dataclass(frozen=True)
class CompensationSettings:
    controller: CompensationConfig = field(default_factory=CompensationConfig)
    delay_s: float = 60
    api_url: str = 'http://127.0.0.1:8012'

    def __post_init__(self) -> None:
        if not np.isfinite(self.delay_s) or self.delay_s <= 0:
            raise ValueError('Telemetry delay must be finite and positive')


class CompensationRecorder:
    """评估真值和决策记录；不参与控制器输入或动作选择。"""

    def __init__(self, output: Path):
        self.output = output
        self.events: list[dict[str, Any]] = []
        self.truths: list[dict[str, Any]] = []
        self.stream = (output / 'compensation_decisions.jsonl').open('w')

    def record(self, reading: TrafficReading, event: dict[str, Any]) -> None:
        self.events.append(event)
        self.stream.write(json.dumps(event, allow_nan=False) + '\n')
        self.stream.flush()
        self.truths.append(dict(time_s=reading.time_s, true_backlog=reading.backlog,
                                logical_halting=reading.logical_halting, source_pending=reading.source_pending))

    def close(self, mode: str, successful_calls: int, failed_calls: int) -> dict[str, Any]:
        self.stream.close()
        with (self.output / 'compensation_truth.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['time_s', 'true_backlog', 'logical_halting', 'source_pending'])
            writer.writeheader()
            writer.writerows(self.truths)
        errors = [abs(e['current_estimate'] - t['true_backlog'])
                  for e, t in zip(self.events, self.truths, strict=True) if 'current_estimate' in e]
        result = dict(mode=mode, successful_api_calls=successful_calls,
                      failed_api_calls=failed_calls,
                      overrides=sum(e['override'] for e in self.events),
                      overrides_using_api_prediction=sum(e['override'] and e['status'] in
                          ('api_success', 'cached_api_prediction') for e in self.events),
                      status_counts={status: sum(e['status'] == status for e in self.events)
                                     for status in sorted({e['status'] for e in self.events})},
                      current_state_estimate_mae=float(np.mean(errors)) if errors else None,
                      actor_updated=False, physical_models_trained=False)
        (self.output / 'compensation_summary.json').write_text(json.dumps(result, indent=2))
        return result


class CompensationRuntime:
    """只组合组件，不访问TraCI、actor、critic或优化器。"""

    def __init__(self, source: TelemetrySource, controller: TrafficCompensator,
                 delay: DelayedTelemetry, recorder: CompensationRecorder, agent_index: int,
                 initial_time: float):
        self.source, self.controller = source, controller
        self.delay, self.recorder = delay, recorder
        self.index, self.last_service = agent_index, initial_time

    def before_step(self, actions: np.ndarray, available: list[np.ndarray]) -> np.ndarray:
        reading = self.source.read()
        self.delay.publish(reading.time_s, reading.backlog)
        delivered = self.delay.release(reading.time_s)
        self.controller.observe(delivered)
        if reading.served:
            self.last_service = reading.time_s
        action, event = self.controller.choose(reading.time_s, int(actions[self.index]), self.last_service,
                                               np.asarray(available[self.index]))
        event['delivered_messages'] = delivered
        self.recorder.record(reading, event)
        modified = actions.copy()
        modified[self.index] = action
        return modified

    def close(self) -> dict[str, Any]:
        return self.recorder.close(self.controller.config.mode, self.controller.successful_calls,
                                   self.controller.failed_calls)


def build_compensation(sensor: SumoApproachSensor, agents: list[str], output: Path,
                       settings: CompensationSettings) -> CompensationRuntime:
    cfg = settings.controller
    controller = TrafficCompensator(cfg, NumericDynamicsClient(settings.api_url, timeout=cfg.max_api_seconds))
    (output / 'information_contract.json').write_text(json.dumps(dict(
        signal_id=sensor.approach.signal_id, actor='unchanged_frozen_local_policy', config=asdict(cfg),
        telemetry_delay_s=settings.delay_s, telemetry='logical_approach_halting_plus_source_pending',
        source_edge=sensor.approach.source_edge, sensor_lanes=sensor.lanes,
        control_inputs='delivered_past_aggregate_messages_and_current_local_signal_state',
        additional_information_vs_original_IPPO=True, future_demand_input=False,
        current_truth_used_for_control=False, prediction_supports_candidate_actions=False,
        fallback='same_rule_using_latest_delivered_observation',
    ), indent=2))
    return CompensationRuntime(sensor, controller, DelayedTelemetry(settings.delay_s),
                               CompensationRecorder(output), agents.index(sensor.approach.signal_id),
                               sensor.root.sim_step)
