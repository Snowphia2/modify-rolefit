"""Controller views preserve source monitoring slots and select only actuators."""
from __future__ import annotations
import numpy as np


def control_signals(signals: dict) -> dict:
    indices=signals.get('control_indices',np.arange(signals['frequency'].shape[1]))
    result=dict(signals)
    for name in ('frequency','theta','power','source_voltage','source_current_rms_a','source_current_peak_a','active_agents'):
        if name in signals:result[name]=signals[name][:,indices]
    result.pop('control_indices',None)
    return result


def control_mask(signals: dict) -> np.ndarray:
    viewed=control_signals(signals)
    return viewed.get('active_agents',np.ones_like(viewed['frequency'],bool))
