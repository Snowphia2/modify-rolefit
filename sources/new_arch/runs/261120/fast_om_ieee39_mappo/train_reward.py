"""在独立训练进程中为 IEEE39 实验接入频率回稳奖励。"""

from __future__ import annotations

import hashlib
import math
import sys
from collections import deque
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

from config import FAST_OM_DIR

if __name__ == "__main__":
    sys.path.insert(0, str(FAST_OM_DIR))

from vsg_bench import train_mappo
from vsg_bench.backends import ElectricalBackend
from vsg_bench.modeling import ModelingConfig, ModelingState


ROCOF_WEIGHTS = {"mappo_frequency_recovery": 0.0, "mappo_frequency_recovery_rocof": 0.2}
ROCOF_WINDOW_S = 0.1


class FrequencyRecoveryModel(ModelingState):
    def __init__(self, backend: ElectricalBackend, config: ModelingConfig, *, reward_method: str) -> None:
        self.reward_method = reward_method
        self.rocof_weight = ROCOF_WEIGHTS[reward_method]
        decision_s = backend.scenario.decision_s
        window_steps = round(ROCOF_WINDOW_S / decision_s)
        if self.rocof_weight and (
            window_steps < 1 or not math.isclose(window_steps * decision_s, ROCOF_WINDOW_S)
        ):
            raise ValueError("RoCoF 时间窗必须是决策周期的整数倍")
        self.rocof_history: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=window_steps + 1)
        super().__init__(backend, config)
        self.frequency_limit_hz = self.monitor_task.rated_error_hz
        self.rocof_scale_hz_s = self.frequency_limit_hz / ROCOF_WINDOW_S

    def reset(self) -> None:
        super().reset()
        self.rocof_history.clear()

    def reward(
        self, previous: dict, successor: dict, before_d: float,
        before_normal: bool, terminated: bool, failure: bool,
    ) -> np.ndarray:
        dt = float(successor["time"][0] - previous["time"][0])
        frequency = successor["frequency"][0]
        live = successor["active_agents"][0]
        error = np.abs(frequency[live] - self.monitor_task.reference_hz).max()
        outside_recovery_band = self.history.components["rated_error"] >= 1.0
        cost = error / self.frequency_limit_hz + float(outside_recovery_band)

        if self.rocof_weight:
            if not self.rocof_history:
                self.rocof_history.append(
                    (previous["frequency"][0].copy(), previous["active_agents"][0].copy())
                )
            self.rocof_history.append((frequency.copy(), live.copy()))
            if len(self.rocof_history) == self.rocof_history.maxlen:
                old_frequency, old_live = self.rocof_history[0]
                shared_live = live & old_live
                frequency_change = np.abs(frequency[shared_live] - old_frequency[shared_live])
                rocof = frequency_change.max(initial=0.0) / ROCOF_WINDOW_S
                cost += self.rocof_weight * rocof / self.rocof_scale_hz_s

        return np.array([-dt * cost - self.config.failure_penalty * failure], dtype=np.float32)

    def metadata(self) -> dict:
        return {
            **super().metadata(),
            "training_reward": {
                "method": self.reward_method,
                "frequency_limit_hz": self.frequency_limit_hz,
                "confirmation_s": self.monitor_task.confirmation_s,
                "rocof_weight": self.rocof_weight,
                "rocof_window_s": ROCOF_WINDOW_S,
                "rocof_scale_hz_s": self.rocof_scale_hz_s,
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
        }


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ROCOF_WEIGHTS:
        raise SystemExit("请通过同目录 config.py 选择频率回稳奖励。")
    # 保留原训练器 CLI 和冻结评估可识别的 mappo_tracking 格式。
    reward_method = sys.argv.pop(1)
    with patch.object(train_mappo, "ModelingState", partial(FrequencyRecoveryModel, reward_method=reward_method)):
        train_mappo.main()
