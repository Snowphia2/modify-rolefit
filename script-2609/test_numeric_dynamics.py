"""接口校验与预测起点；不用下载权重、不训练。"""

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from mmarl_custom.world_models.numeric_dynamics import FIMODEPredictor, TrajectoryRequest


def test_requires_synchronized_increasing_observations() -> None:
    request = TrajectoryRequest([float(i) for i in range(8)], [[float(i)] for i in range(8)], [8, 9])
    assert request.arrays(3)[1].shape == (8, 1)
    request.context_times[-1] = request.context_times[-2]
    with pytest.raises(ValueError, match='increase strictly'):
        request.arrays(3)


def test_rejects_future_leakage_and_unknown_actions() -> None:
    with pytest.raises(ValueError, match='follow context_times'):
        TrajectoryRequest([float(i) for i in range(8)], [[float(i)] for i in range(8)], [7, 8]).arrays(3)
    with pytest.raises(ValueError, match='shape'):
        TrajectoryRequest([float(i) for i in range(8)], [[float(i)] * 4 for i in range(8)], [8]).arrays(3)
    with pytest.raises(TypeError):
        cast(Any, TrajectoryRequest)(context_times=[], context_states=[], future_times=[], actions=[0])


def test_fim_integration_starts_from_last_observed_time() -> None:
    # 用已知 dx/dt=1 的向量场替身验证适配器，不替代真正模型的连通性样例。
    predictor = FIMODEPredictor.__new__(FIMODEPredictor)
    predictor.torch = torch
    predictor.parameter_count = 0
    predictor.load_seconds = 0
    concept = SimpleNamespace(_states_norm_stats=None)
    predictor.model = SimpleNamespace(
        trajectory_encoding=lambda *args: (1, None, concept),
        pad_if_necessary=lambda x: x,
        spatial_norm=SimpleNamespace(normalization_map=lambda x, _: x),
        function_decoding=lambda x, *args: torch.ones_like(x),
        # 模拟上游用 torch.func.grad 计算归一化导数，防止 inference_mode 将导数静默置零。
        get_prediction_for_eval=lambda x: x * torch.func.grad(lambda v: v * v)(torch.tensor(1.0)) / 2,
    )
    request = TrajectoryRequest([float(i) for i in range(8)], [[float(i)] for i in range(8)], [8, 10])
    result = predictor.predict(request)
    np.testing.assert_allclose(result.predicted_states, [[8], [10]], atol=1e-5)
    assert not result.trained_or_finetuned
    assert not result.supports_action_intervention
