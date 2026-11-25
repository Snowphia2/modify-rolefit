"""独立运行 C++ 环境，不启动训练。"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vendor/envpool"), str(ROOT / "native")]
from adapter import NativeVectorEnv

p = argparse.ArgumentParser()
p.add_argument("--task", default="VSG39Fault-v0")
p.add_argument("--num-envs", type=int, default=4)
p.add_argument("--steps", type=int, default=20)
a = p.parse_args()
e = NativeVectorEnv(a.task, a.num_envs, 3, horizon_s=0.1, survival_only=True)
for _ in range(a.steps):
    obs, critic, reward, terminated, truncated, info = e.step(np.zeros((a.num_envs, e.ng, 2)))
    if info["episodes"]:
        print(json.dumps(info["episodes"], ensure_ascii=False))
    ids = np.flatnonzero(terminated | truncated)
    if len(ids):
        e.reset(ids, durations=np.full(len(ids), 0.3))
e.close()
