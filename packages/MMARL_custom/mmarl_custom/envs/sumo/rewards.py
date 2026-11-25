"""奖励聚合：实际奖励函数由SUMO配置选择，学习模式只决定是否聚合。"""

import numpy as np


def aggregate_rewards(native: dict[str, float], agents: list[str], decentralized: bool) -> list[list[float]]:
    values = np.asarray([native[agent] for agent in agents], dtype=np.float64)
    if values.shape != (len(agents),) or not np.isfinite(values).all():
        raise ValueError('Expected one finite scalar reward per signal')
    if decentralized:
        return values[:, None].tolist()
    return [[float(values.mean())] for _ in agents]
