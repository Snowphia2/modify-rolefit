"""课程参数更新与局部重置，检查未重置环境保持原有轨迹。"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "native"), str(ROOT / "vendor/envpool")]
from adapter import NativeVectorEnv


@pytest.mark.parametrize("task", ["VSG39Fault-v0", "VSG118Fault-v0", "VSG118TwoFault-v0"])
def test_update_duration_partial_reset(task):
    changed = NativeVectorEnv(task, 3, 2, horizon_s=0.2, fault_on=0.02, durations=[0, 0.01, 0.02])
    reference = NativeVectorEnv(task, 3, 1, horizon_s=0.2, fault_on=0.02, durations=[0, 0.01, 0.02])
    action = np.zeros((3, changed.ng, 2))
    for _ in range(3):
        a = changed.step(action)
        b = reference.step(action)
        np.testing.assert_array_equal(a[0], b[0])
    old = changed.state["x"].copy()
    changed.reset([1], durations=[0.04])
    reference.reset([1], durations=[0.04])
    np.testing.assert_array_equal(changed.state["x"][[0, 2]], old[[0, 2]])
    for _ in range(7):
        a = changed.step(action)
        b = reference.step(action)
        np.testing.assert_array_equal(a[0], b[0])
    changed.close()
    reference.close()


def test_scenario_validation_and_inflight_update():
    env = NativeVectorEnv("VSG39Fault-v0", 2, 1, horizon_s=0.1)
    with pytest.raises(RuntimeError):
        env.pool._set_scenarios([0], [-1.0], [])
    with pytest.raises(RuntimeError):
        env.pool._set_scenarios([0, 0], [0.1, 0.2], [])
    env.pool.send(np.zeros((2, 10, 2)))
    with pytest.raises(RuntimeError):
        env.pool._set_scenarios([0], [0.1], [])
    env.pool.recv()
    env.close()
