"""可选的预训练模型后端；只由独立推理服务加载。"""

from pathlib import Path
from time import perf_counter
from typing import Any, cast
import importlib
import numpy as np
from .prediction import TrajectoryRequest, TrajectoryPrediction

def _result(name: str, future: np.ndarray, states: np.ndarray, elapsed: float,
            load_seconds: float, parameter_count: int, equations: str | None = None) -> TrajectoryPrediction:
    if states.ndim != 2 or len(states) != len(future) or not np.isfinite(states).all():
        raise RuntimeError(f'{name} returned an invalid or nonfinite trajectory')
    return TrajectoryPrediction(name, future.tolist(), states.tolist(), elapsed,
                                load_seconds, parameter_count, equations)


class FIMODEPredictor:
    """官方 FIM-ODE 权重；上下文编码一次，随后解码向量场并积分。"""

    def __init__(self, checkpoint_dir: Path):
        import torch
        load_fim_ode_local = cast(Any, importlib.import_module("fim.models.ode")).load_fim_ode_local

        started = perf_counter()
        self.model = load_fim_ode_local(checkpoint_dir, device='cpu').eval()
        self.model.requires_grad_(False)
        self.parameter_count = sum(p.numel() for p in self.model.parameters())
        self.load_seconds = perf_counter() - started
        self.torch = torch

    def predict(self, request: TrajectoryRequest) -> TrajectoryPrediction:
        from scipy.integrate import solve_ivp

        times, states, future = request.arrays(3)
        started = perf_counter()
        torch = self.torch
        dim = states.shape[1]
        traj = torch.tensor(states, dtype=torch.float32)[None, None]
        observed_times = torch.tensor(times, dtype=torch.float32)[None, None, :, None]
        mask = torch.ones(1, 1, len(times), 1, dtype=torch.bool)
        # 上游归一化通过 torch.func.grad 求坐标变换导数；inference_mode 会使其变成 0。
        # no_grad 保留这些局部导数运算，同时禁止建立模型训练的反向图。
        with torch.no_grad():
            wrapped_dim, feature_mask, concept = self.model.trajectory_encoding(traj, observed_times, mask)
        evaluations = 0

        def vector_field(time: float, state: np.ndarray) -> np.ndarray:
            nonlocal evaluations
            evaluations += 1
            if evaluations > 5000:
                raise RuntimeError('FIM-ODE integration exceeded 5000 vector field evaluations')
            with torch.no_grad():
                location = self.model.pad_if_necessary(torch.tensor(state, dtype=torch.float32)[None, None])
                normalized = self.model.spatial_norm.normalization_map(location, concept._states_norm_stats)
                output = self.model.function_decoding(normalized, feature_mask, wrapped_dim, concept)
                derivative = self.model.get_prediction_for_eval(output)[0, 0, :dim].cpu().numpy()
            if not np.isfinite(derivative).all():
                raise RuntimeError('FIM-ODE produced a nonfinite derivative')
            return derivative

        solution = solve_ivp(vector_field, (float(times[-1]), float(future[-1])), states[-1],
                             t_eval=future, method='RK45', rtol=1e-4, atol=1e-6)
        if not solution.success:
            raise RuntimeError(f'FIM-ODE integration failed: {solution.message}')
        return _result('fim-ode', future, solution.y.T, perf_counter() - started,
                       self.load_seconds, self.parameter_count)


class ODEFormerPredictor:
    """加载官方完整模型；fit 只生成/排序方程，不调用常数优化。"""

    def __init__(self, checkpoint: Path, beam_size: int = 5):
        import torch
        odeformer_utils = importlib.import_module("odeformer.utils")
        SymbolicTransformerRegressor = cast(Any, importlib.import_module("odeformer.model")).SymbolicTransformerRegressor

        started = perf_counter()
        cast(Any, odeformer_utils).CUDA = False
        model = torch.load(checkpoint, map_location='cpu', weights_only=False)
        model = model.to('cpu').eval()
        model.requires_grad_(False)
        model.device = torch.device('cpu')
        model.env.params.cpu = True
        self.regressor = SymbolicTransformerRegressor(model=model)
        self.regressor.set_model_args({'beam_size': beam_size, 'beam_temperature': 0.1})
        self.parameter_count = sum(p.numel() for p in model.parameters())
        self.max_dimension = model.env.params.max_dimension
        self.load_seconds = perf_counter() - started
        self.torch = torch

    def predict(self, request: TrajectoryRequest) -> TrajectoryPrediction:
        times, states, future = request.arrays(self.max_dimension)
        started = perf_counter()
        with self.torch.inference_mode():
            candidates = self.regressor.fit(times.copy(), states.copy(), verbose=False)
            if not candidates[0] or candidates[0][0] is None:
                raise RuntimeError('ODEFormer did not generate a valid equation')
            equations = candidates[0][0].infix()
            # 积分初值对应上下文最后时刻，而非第一个预测时刻。
            prediction = self.regressor.predict(np.r_[times[-1], future], states[-1])
        if prediction is None:
            raise RuntimeError('ODEFormer equation integration failed')
        return _result('odeformer', future, np.asarray(prediction)[1:], perf_counter() - started,
                       self.load_seconds, self.parameter_count, equations)


