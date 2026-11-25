"""本地IPPO的观测与奖励契约，不访问全网统计、拓扑或未来事件。"""

from __future__ import annotations

import numpy as np

from .features import kang_observation
from .signals import control_signals


FEATURES = (
    'frequency_error_over_2hz', 'rocof_over_10hz_s', 'power_over_1e9w',
    'source_voltage_over_base', 'previous_M_command', 'previous_D_command',
    'elapsed_time_fraction', 'remaining_time_fraction',
)


def local_observations(signals: dict, previous: dict | None, command: np.ndarray,
                       end_s: float, reference_hz: float = 60.,
                       voltage_base_v: float = 22000.) -> tuple[np.ndarray, np.ndarray]:
    local = control_signals(signals)
    old = control_signals(previous) if previous is not None else None
    raw = kang_observation(local, old, reference_hz)
    if command.shape != (*raw.shape[:2], 2):
        raise ValueError('Local IPPO requires one M/D command per controlled source')
    if not np.isfinite([end_s, reference_hz, voltage_base_v]).all() or min(end_s, reference_hz, voltage_base_v) <= 0:
        raise ValueError('Local observation scales must be finite and positive')
    time = np.broadcast_to(local['time'][:, None] / end_s, raw.shape[:2])
    obs = np.stack([
        (raw[..., 0] - reference_hz) / 2, raw[..., 1] / 10,
        local['power'] / 1e9, local['source_voltage'] / voltage_base_v,
        command[..., 0], command[..., 1], time, 1 - time,
    ], axis=-1)
    live = local.get('active_agents', np.ones(raw.shape[:2], dtype=bool))
    if live.dtype != bool or live.shape != raw.shape[:2] or not np.isfinite(obs).all():
        raise ValueError('Invalid local IPPO observations or source mask')
    return np.where(live[..., None], obs, 0.).astype(np.float32), raw


def local_rewards(raw: np.ndarray, live: np.ndarray, reference_hz: float = 60.) -> np.ndarray:
    """按本机频差与RoCoF给奖励；没有全网求和或全局失败惩罚。"""
    if raw.ndim != 3 or raw.shape[-1] != 3 or live.shape != raw.shape[:2] or live.dtype != bool:
        raise ValueError('Expected local frequency/RoCoF/time and boolean operating mask')
    if not np.isfinite(raw).all():
        raise ValueError('Local reward inputs must be finite')
    error = np.abs(raw[..., 0] - reference_hz)
    alpha = np.select([error < .1, error < .2, error < .3], [100., 1000., 1500.], default=2000.)
    cost = alpha * error**2 + 5 * raw[..., 1]**2
    return np.where(live, -cost, 0.).astype(np.float32)
