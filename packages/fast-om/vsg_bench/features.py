"""Causal features and tracking rewards, separate from electrical evolution."""
from __future__ import annotations

import numpy as np


def kang_observation(signals: dict, previous: dict | None, reference_hz: float = 60.) -> np.ndarray:
    f = signals["frequency"]
    if previous is None:
        derivative = np.zeros_like(f)
    else:
        dt = signals["time"]-previous["time"]
        if np.any(dt <= 0):
            raise ValueError("RoCoF requires a previous physical time")
        derivative = (f-previous["frequency"])/dt[:, None]
    return np.stack([f, derivative, np.broadcast_to(signals["time"][:, None], f.shape)], axis=-1)


def kang_reward(observation: np.ndarray, reference_hz: float = 60., active_agents: np.ndarray | None = None) -> np.ndarray:
    error = np.abs(observation[..., 0]-reference_hz)
    alpha = np.select([error < .1, error < .2, error < .3], [100., 1000., 1500.], default=2000.)
    costs = alpha*error**2+5*observation[..., 1]**2
    if active_agents is not None:
        _validate_active(active_agents, error.shape)
        costs = np.where(active_agents, costs, 0.)
    return -costs.sum(axis=-1)


def _validate_active(active: np.ndarray, shape: tuple) -> None:
    if active.shape != shape or active.dtype != bool:
        raise ValueError("Operating control mask must be boolean with the expected shape")


def yang_reward(frequency: np.ndarray, adjacency: np.ndarray, offsets: np.ndarray,
                active_agents: np.ndarray | None = None) -> np.ndarray:
    """Local observed mean, neighbor dispersion, team-mean parameter cost.

    The published angular-frequency convention must be supplied by the caller;
    passing Hz creates a separately named Hz-adapted reward.
    """
    n = frequency.shape[-1]
    if adjacency.shape != (n, n) or offsets.shape != (*frequency.shape, 2):
        raise ValueError("Invalid adjacency or parameter offset shape")
    weights = np.array(adjacency, dtype=float, copy=True)
    if np.any(weights < 0) or not np.isfinite(weights).all():
        raise ValueError("Adjacency weights must be finite and nonnegative")
    np.fill_diagonal(weights, 1.)
    if active_agents is not None:
        _validate_active(active_agents, frequency.shape)
        weights = weights[None]*active_agents[:, None, :]
        counts = weights.sum(axis=-1)
        local_mean = np.sum(frequency[:, None, :]*weights, axis=-1)/np.maximum(counts, 1.)
        deviations = frequency[:, None, :]-local_mean[:, :, None]
        cost = (deviations**2*weights).sum(axis=-1)
        means = (offsets*active_agents[..., None]).sum(axis=1)/np.maximum(active_agents.sum(axis=1), 1)[:, None]
        return np.where(active_agents, -100*cost-(means**2).sum(axis=-1)[:, None], 0.)
    local_mean = frequency@weights.T/weights.sum(axis=1)
    deviations = frequency[:, None, :]-local_mean[:, :, None]
    cost = (deviations**2*weights[None]).sum(axis=-1)
    means = offsets.mean(axis=1)
    return -100*cost-(means**2).sum(axis=-1)[:, None]


class PotentialReward:
    """Abnormal physical time plus bounded potential difference.

    Absorbing terminal potential is zero; rollout truncation does not zero it.
    A terminated failure's penalty is explicit and separately configured.
    """
    def __init__(self, gamma: float = .99, scale: float = 1., failure_penalty: float = 0.):
        if not 0 < gamma <= 1 or scale <= 0 or failure_penalty < 0:
            raise ValueError("Invalid potential reward configuration")
        self.gamma, self.scale, self.failure_penalty = gamma, scale, failure_penalty

    def potential(self, deviation: np.ndarray) -> np.ndarray:
        if not np.isfinite(deviation).all() or np.any(deviation < 0):
            raise ValueError("Deviation must be finite and nonnegative")
        return -deviation/(deviation+self.scale)

    def __call__(self, deviation: np.ndarray, next_deviation: np.ndarray,
                 abnormal: np.ndarray, dt: float, terminated: np.ndarray,
                 failure: np.ndarray) -> np.ndarray:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Physical duration must be positive")
        before = self.potential(deviation)
        after = np.where(terminated, 0., self.potential(next_deviation))
        return -abnormal.astype(float)*dt+self.gamma*after-before-self.failure_penalty*failure
