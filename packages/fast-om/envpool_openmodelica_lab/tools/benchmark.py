"""同一动作与决策步口径的完整环境基准，包含观测及奖励。"""

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vendor/envpool"), str(ROOT / "oracle")]
import envpool
from openmodelica_vsg.ieee118.env import FaultConfig as Config118
from openmodelica_vsg.ieee118.env import FaultEnv as Env118
from openmodelica_vsg.ieee118.plant import FaultPlant as Plant118
from openmodelica_vsg.marl.fault_env import FaultConfig as Config39
from openmodelica_vsg.marl.fault_env import FaultEnv as Env39
from openmodelica_vsg.marl.fault_plant import FaultPlant as Plant39

rows = []
with threadpool_limits(1):
    for task in ["VSG39Fault-v0", "VSG118Fault-v0", "VSG118TwoFault-v0"]:
        n = 8
        steps = 80
        h = 0.001
        ng = 10 if "39" in task else 54
        start = time.perf_counter()
        if "39" in task:
            ref = Env39(
                Plant39(n, matrices_dir=ROOT / "oracle/openmodelica_vsg/build/marl_fault"),
                Config39(horizon_s=30, survival_only=True),
            )
        else:
            ref = Env118(
                Plant118(n, fault_buses=(69, 89) if "Two" in task else (69,)),
                Config118(horizon_s=30, survival_only=True),
            )
        ref.reset(durations=np.full(n, 0.7))
        action = np.zeros((n, ng, 2))
        ref.step(action)
        for i in range(steps):
            ref.step(action)
        # 第一遍使矩阵分解及缓冲稳定，测量第二遍。
        start = time.perf_counter()
        for i in range(steps):
            ref.step(action)
        elapsed = time.perf_counter() - start
        rows.append(
            dict(
                task=task,
                implementation="Python参照",
                threads=1,
                environments=n,
                decision_steps=n * steps,
                seconds=elapsed,
                steps_per_second=n * steps / elapsed,
            )
        )
        del ref
        gc.collect()
        for threads in [1, 2, 3]:
            cpp = envpool.make_gymnasium(
                task, num_envs=n, num_threads=threads, horizon_s=30, survival_only=True
            )
            cpp.reset()
            for _ in range(steps + 1):
                cpp.step(action)
            start = time.perf_counter()
            for _ in range(steps):
                _, _, _, _, info = cpp.step(action)
                assert not info["solver_error"].any() and not info["invalid_transition"].any()
            elapsed = time.perf_counter() - start
            rows.append(
                dict(
                    task=task,
                    implementation="C++ EnvPool",
                    threads=threads,
                    environments=n,
                    decision_steps=n * steps,
                    seconds=elapsed,
                    steps_per_second=n * steps / elapsed,
                )
            )
            cpp.close()
        (ROOT / "reports/benchmark.json").write_text(
            json.dumps(rows, indent=2, ensure_ascii=False) + "\n"
        )
        print(json.dumps(rows[-4:], ensure_ascii=False), flush=True)
