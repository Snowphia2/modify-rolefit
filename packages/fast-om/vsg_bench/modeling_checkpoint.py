"""Explicit causal modeling memory for weights-only-loadable MAPPO snapshots."""
from __future__ import annotations
from collections import deque
from dataclasses import asdict
import math
import numpy as np
import torch
from .modeling import ModelingState


def modeling_state(builder: ModelingState) -> dict:
    h, tree = builder.history, builder.history.extrema
    queue = list(tree.queue)
    slots = [slot for _, slot in queue]
    return dict(version=2, config=asdict(builder.config), time_scale_s=builder.time_scale_s,
                task=asdict(h.task), n_sources=h.n, leaves=tree.leaves,
                last_time=builder.last_time, counter=tree.counter,
                queue_times=[time for time, _ in queue], queue_slots=slots,
                values=torch.from_numpy(tree.minimum[tree.leaves+np.asarray(slots, dtype=int)].copy()),
                excess=list(h.excess), d=h.d, delta_d=h.delta_d, normal=h.normal,
                components=dict(h.components), raw_times=[t for t, _, _, _ in builder.raw_history],
                raw_frequency=torch.from_numpy(np.array([f for _, f, _, _ in builder.raw_history], dtype=np.float64).reshape(-1, h.n)),
                raw_theta=torch.from_numpy(np.array([a for _, _, a, _ in builder.raw_history], dtype=np.float64).reshape(-1, h.n)),
                raw_active=torch.from_numpy(np.array([a for _, _, _, a in builder.raw_history], dtype=bool).reshape(-1, h.n)))


def restore_modeling_state(builder: ModelingState, state: dict) -> None:
    h, tree = builder.history, builder.history.extrema
    if (state.get('version') != 2 or state['config'] != asdict(builder.config)
            or state['task'] != asdict(h.task) or state['n_sources'] != h.n
            or state['time_scale_s'] != builder.time_scale_s or state['leaves'] != tree.leaves):
        raise ValueError('Modeling snapshot configuration differs')
    times, slots, counter = state['queue_times'], state['queue_slots'], state['counter']
    values = state['values'].cpu().numpy()
    last = state['last_time']
    if (type(counter) is not int or counter < 1 or not times or len(times) != len(slots)
            or len(slots) > tree.leaves or len(set(slots)) != len(slots)
            or any(type(s) is not int or not 0 <= s < tree.leaves for s in slots)
            or slots != [i % tree.leaves for i in range(counter-len(slots), counter)]
            or values.dtype != np.float64 or values.shape != (len(slots), tree.minimum.shape[1])
            or not np.isfinite(values).all() or not all(math.isfinite(t) for t in times)
            or any(b <= a for a, b in zip(times, times[1:])) or times[-1] != last
            or times[0] < last-tree.window_s-1e-9):
        raise ValueError('Modeling snapshot causal extrema window differs')
    excess = state['excess']
    if (not excess or any(len(e) != 2 or not all(math.isfinite(x) for x in e) or e[1] < 0 for e in excess)
            or any(b[0] <= a[0] for a, b in zip(excess, excess[1:]))
            or excess[-1][0] != last or excess[0][0] < last-h.deviation_window_s-1e-9
            or not math.isfinite(state['d']) or not math.isfinite(state['delta_d'])
            or state['d'] != float(np.sqrt(np.mean([e**2 for _, e in excess])))
            or type(state['normal']) is not bool
            or any(not math.isfinite(v) or v < 0 for v in state['components'].values())):
        raise ValueError('Modeling snapshot deviation window differs')
    raw_times = state['raw_times']
    raw_f, raw_theta = state['raw_frequency'].cpu().numpy(), state['raw_theta'].cpu().numpy()
    raw_active = state['raw_active'].cpu().numpy()
    common = builder.config.information_mode == 'common_causal'
    if (raw_f.shape != (len(raw_times), h.n) or raw_theta.shape != raw_f.shape
            or raw_f.dtype != np.float64 or raw_theta.dtype != np.float64
            or raw_active.shape != raw_f.shape or raw_active.dtype != bool
            or (len(raw_times) > 0 and not raw_active.any(axis=1).all())
            or not np.isfinite(raw_f).all() or not np.isfinite(raw_theta).all()
            or not all(math.isfinite(t) for t in raw_times)
            or any(b <= a for a, b in zip(raw_times, raw_times[1:]))
            or (common and (not raw_times or len(raw_times) > builder.raw_capacity or raw_times[-1] != last
                            or raw_times[0] < last-builder.raw_window_s-1e-9))
            or (not common and raw_times)):
        raise ValueError('Modeling snapshot common causal history differs')
    # Empty leaves retain intentional +/-infinity, never serialized as samples.
    tree.minimum.fill(np.inf)
    tree.maximum.fill(-np.inf)
    for slot, value in zip(slots, values):
        tree._set(slot, value, value)
    tree.queue, tree.counter = deque(zip(times, slots)), counter
    h.excess = deque((float(t), float(e)) for t, e in excess)
    h.d, h.delta_d, h.normal, h.components = state['d'], state['delta_d'], state['normal'], dict(state['components'])
    builder.raw_history = deque((t, f.copy(), a.copy(), m.copy()) for t, f, a, m in zip(raw_times, raw_f, raw_theta, raw_active))
    builder.last_time = last
