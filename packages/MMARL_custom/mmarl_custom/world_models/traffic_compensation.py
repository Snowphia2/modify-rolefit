"""冻结策略外的延迟遥测预测补偿；模型只估计状态，不推演候选动作。"""

from collections import deque
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any, Literal

import numpy as np

from .prediction import Predictor, TrajectoryRequest

CompensationMode = Literal['ippo', 'persistence', 'fim-ode', 'odeformer']


class DelayedTelemetry:
    """模拟带时间戳的聚合传感器消息；尚未到达的值不交给控制器。"""

    def __init__(self, delay_s: float = 60):
        if delay_s <= 0:
            raise ValueError('Telemetry delay must be positive')
        self.delay_s = delay_s
        self.pending: deque[tuple[float, float]] = deque()

    def publish(self, timestamp: float, value: float) -> None:
        if not np.isfinite([timestamp, value]).all() or value < 0:
            raise ValueError('Telemetry must contain a finite timestamp and nonnegative backlog')
        if self.pending and timestamp <= self.pending[-1][0]:
            raise ValueError('Telemetry timestamps must increase')
        self.pending.append((timestamp, value))

    def release(self, now: float) -> list[tuple[float, float]]:
        delivered = []
        while self.pending and self.pending[0][0] <= now - self.delay_s:
            delivered.append(self.pending.popleft())
        return delivered


@dataclass(frozen=True)
class CompensationConfig:
    mode: CompensationMode = 'fim-ode'
    target_phase: int = 2
    backlog_threshold: float = 8
    min_unserved_s: float = 90
    context_points: int = 32
    min_context_points: int = 8
    refresh_s: float = 60
    forecast_s: float = 60
    max_backlog: float = 2000
    max_api_seconds: float = 10

    def __post_init__(self) -> None:
        if self.mode not in ('ippo', 'persistence', 'fim-ode', 'odeformer'):
            raise ValueError('Unknown compensation mode')
        if not 8 <= self.min_context_points <= self.context_points:
            raise ValueError('Context must provide at least eight observations')
        if min(self.backlog_threshold, self.min_unserved_s, self.refresh_s,
               self.forecast_s, self.max_backlog, self.max_api_seconds) <= 0:
            raise ValueError('Compensation limits must be positive')


class TrafficCompensator:
    """只接收已释放的遥测历史和本地信号状态；没有当前真值参数。"""

    def __init__(self, config: CompensationConfig, client: Predictor | None = None):
        self.config = config
        self.client = client
        self.history: deque[tuple[float, float]] = deque(maxlen=config.context_points)
        self.last_attempt = float('-inf')
        self.cached_times: list[float] = []
        self.cached_values: list[float] = []
        self.successful_calls = 0
        self.failed_calls = 0

    def observe(self, messages: list[tuple[float, float]]) -> None:
        for timestamp, value in messages:
            if not np.isfinite([timestamp, value]).all() or value < 0:
                raise ValueError('Invalid delivered telemetry')
            if self.history and timestamp <= self.history[-1][0]:
                raise ValueError('Delivered telemetry timestamps must increase')
            self.history.append((timestamp, value))

    def choose(self, now: float, base_action: int, last_service: float,
               available: np.ndarray) -> tuple[int, dict[str, Any]]:
        cfg = self.config
        event: dict[str, Any] = dict(time_s=now, mode=cfg.mode, base_action=base_action,
                                     selected_action=base_action, override=False,
                                     status='disabled', successful_api_calls=self.successful_calls)
        if cfg.mode == 'ippo':
            return base_action, event
        if not self.history:
            event['status'] = 'no_delivered_telemetry'
            return base_action, event
        if self.history[-1][0] >= now:
            raise ValueError('Compensator requires genuinely delayed observations')
        latest_time, latest_value = self.history[-1]
        current_estimate = latest_value
        risk = latest_value
        event.update(context_latest_time_s=latest_time, observation_age_s=now-latest_time,
                     context_size=len(self.history), status='persistence')
        if cfg.mode in ('fim-ode', 'odeformer'):
            variable = np.ptp([v for _, v in self.history]) > 0
            ready = len(self.history) >= cfg.min_context_points and variable
            if ready and now-self.last_attempt >= cfg.refresh_s:
                self.last_attempt = now
                origin = self.history[0][0]
                target_times = [now, now + cfg.forecast_s/2, now + cfg.forecast_s]
                request = TrajectoryRequest(
                    [(t-origin)/60 for t, _ in self.history], [[v] for _, v in self.history],
                    [(t-origin)/60 for t in target_times],
                )
                event['api_request'] = dict(model=cfg.mode, **asdict(request), time_unit='minutes',
                                            physical_time_origin_s=origin, target_times_s=target_times)
                started = perf_counter()
                try:
                    if self.client is None:
                        raise RuntimeError('No API client configured')
                    response = self.client.predict(cfg.mode, request)
                    elapsed = perf_counter()-started
                    event.update(api_seconds=elapsed, api_response=asdict(response))
                    if elapsed > cfg.max_api_seconds:
                        raise ValueError('Prediction exceeded latency budget')
                    if response.model != cfg.mode or response.trained_or_finetuned is not False:
                        raise ValueError('API must identify the requested frozen model')
                    if response.supports_action_intervention is not False:
                        raise ValueError('Expected state predictor, not an action-intervention model')
                    if int(response.parameter_count) <= 0:
                        raise ValueError('API did not identify loaded model parameters')
                    values = np.asarray(response.predicted_states, dtype=float)
                    if values.shape != (3, 1) or not np.isfinite(values).all():
                        raise ValueError('Invalid prediction shape or nonfinite trajectory')
                    if not np.allclose(response.future_times, request.future_times, rtol=0, atol=1e-8):
                        raise ValueError('API response timestamps differ from request')
                    if np.any(values < 0) or np.any(values > cfg.max_backlog):
                        raise ValueError('Prediction outside declared nonnegative backlog bounds')
                    self.cached_times = target_times
                    self.cached_values = values[:, 0].tolist()
                    self.successful_calls += 1
                    event['status'] = 'api_success'
                except Exception as error:
                    self.failed_calls += 1
                    self.cached_times = []
                    self.cached_values = []
                    event.update(status='api_failure_persistence_fallback', error=f'{type(error).__name__}: {error}')
            elif not ready:
                event['status'] = 'warmup_or_constant_persistence_fallback'
            if self.cached_times and self.cached_times[0] <= now <= self.cached_times[-1]:
                current_estimate = float(np.interp(now, self.cached_times, self.cached_values))
                remaining = [v for t, v in zip(self.cached_times, self.cached_values, strict=True) if t >= now]
                risk = max([current_estimate, *remaining])
                if event['status'] != 'api_success':
                    event['status'] = 'cached_api_prediction'
        event.update(current_estimate=current_estimate, risk_estimate=risk,
                     seconds_since_local_service=now-last_service,
                     successful_api_calls=self.successful_calls, failed_api_calls=self.failed_calls)
        if (risk >= cfg.backlog_threshold and now-last_service >= cfg.min_unserved_s
                and 0 <= cfg.target_phase < len(available) and available[cfg.target_phase] == 1):
            event.update(selected_action=cfg.target_phase, override=base_action != cfg.target_phase)
        return int(event['selected_action']), event
