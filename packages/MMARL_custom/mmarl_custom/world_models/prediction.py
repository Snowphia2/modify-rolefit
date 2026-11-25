"""数值预测公共契约与HTTP客户端，不依赖具体模型或强化学习。"""

from dataclasses import asdict, dataclass
import json
from typing import Literal, Protocol
from urllib.request import Request, urlopen
import numpy as np

ModelName = Literal['fim-ode', 'odeformer']


@dataclass
class TrajectoryRequest:
    """单条、同一时间轴上的数值轨迹；future_times 必须晚于上下文。"""

    context_times: list[float]
    context_states: list[list[float]]
    future_times: list[float]

    def arrays(self, max_dimension: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        times = np.asarray(self.context_times, dtype=np.float64)
        states = np.asarray(self.context_states, dtype=np.float64)
        future = np.asarray(self.future_times, dtype=np.float64)
        if times.ndim != 1 or len(times) < 8:
            raise ValueError('context_times requires at least 8 timestamps')
        if states.ndim != 2 or states.shape[0] != len(times) or not 1 <= states.shape[1] <= max_dimension:
            raise ValueError(f'context_states must have shape [T, D], 1 <= D <= {max_dimension}')
        if future.ndim != 1 or len(future) == 0:
            raise ValueError('future_times must be a nonempty timestamp list')
        if not all(np.isfinite(a).all() for a in (times, states, future)):
            raise ValueError('All timestamps and states must be finite')
        if not (np.diff(times) > 0).all() or not (np.diff(future) > 0).all() or future[0] <= times[-1]:
            raise ValueError('Timestamps must increase strictly and future_times must follow context_times')
        if (np.ptp(states, axis=0) == 0).any():
            raise ValueError('Constant state channels must be removed before dynamics inference')
        return times, states, future


@dataclass
class TrajectoryPrediction:
    model: str
    future_times: list[float]
    predicted_states: list[list[float]]
    inference_seconds: float
    load_seconds: float
    parameter_count: int
    equations: str | None = None
    trained_or_finetuned: bool = False
    supports_action_intervention: bool = False


class Predictor(Protocol):
    def predict(self, model: ModelName, request: TrajectoryRequest) -> TrajectoryPrediction: ...


class NumericDynamicsClient:
    """可从原强化学习环境调用的本地 HTTP 客户端，无新模型依赖。"""

    def __init__(self, base_url: str = 'http://127.0.0.1:8011', timeout: float = 120):
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout

    def predict(self, model: ModelName, request: TrajectoryRequest) -> TrajectoryPrediction:
        body = json.dumps({'model': model, **asdict(request)}, allow_nan=False).encode()
        http_request = Request(f'{self.base_url}/predict', data=body,
                               headers={'Content-Type': 'application/json'})
        with urlopen(http_request, timeout=self.timeout) as response:
            return TrajectoryPrediction(**json.load(response))
