"""覆盖故障施加与三相开断的完整环境吞吐，包含重置后的状态传递。"""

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
from openmodelica_vsg.ieee118.env import FaultConfig as C118
from openmodelica_vsg.ieee118.env import FaultEnv as E118
from openmodelica_vsg.ieee118.plant import FaultPlant as P118
from openmodelica_vsg.marl.fault_env import FaultConfig as C39
from openmodelica_vsg.marl.fault_env import FaultEnv as E39
from openmodelica_vsg.marl.fault_plant import FaultPlant as P39

rows = []
with threadpool_limits(1):
    for task in ["VSG39Fault-v0", "VSG118Fault-v0", "VSG118TwoFault-v0"]:
        n = 8
        steps = 24
        repeats = 3
        ng = 10 if "39" in task else 54
        action = np.zeros((n, ng, 2))
        duration = np.full(n, 0.07)
        if "39" in task:
            ref = E39(
                P39(
                    n, fault_on=0.08, matrices_dir=ROOT / "oracle/openmodelica_vsg/build/marl_fault"
                ),
                C39(horizon_s=30, survival_only=True),
            )
        else:
            ref = E118(
                P118(n, fault_on=0.08, fault_buses=(69, 89) if "Two" in task else (69,)),
                C118(horizon_s=30, survival_only=True),
            )
        ref.reset(durations=duration)
        for _ in range(steps):
            ref.step(action)
        elapsed = 0
        for _ in range(repeats):
            ref.reset(durations=duration)
            start = time.perf_counter()
            for __ in range(steps):
                *_, info = ref.step(action)
                assert not info["invalid_transition"].any()
            elapsed += time.perf_counter() - start
        rows.append(
            dict(
                task=task,
                phase="故障施加与三相开断",
                implementation="Python参照",
                threads=1,
                environments=n,
                decision_steps=n * steps * repeats,
                seconds=elapsed,
                steps_per_second=n * steps * repeats / elapsed,
            )
        )
        del ref
        gc.collect()
        for threads in [1, 2, 3]:
            e = envpool.make_gymnasium(
                task,
                num_envs=n,
                num_threads=threads,
                horizon_s=30,
                survival_only=True,
                fault_on=0.08,
                durations=[0.07],
            )
            e.reset()
            for _ in range(steps):
                e.step(action)
            elapsed = 0
            for _ in range(repeats):
                e.reset()
                start = time.perf_counter()
                for __ in range(steps):
                    _, _, terminated, truncated, info = e.step(action)
                    assert not info["solver_error"].any() and not info["invalid_transition"].any()
                    assert not (terminated | truncated).any()
                elapsed += time.perf_counter() - start
            rows.append(
                dict(
                    task=task,
                    phase="故障施加与三相开断",
                    implementation="C++ EnvPool",
                    threads=threads,
                    environments=n,
                    decision_steps=n * steps * repeats,
                    seconds=elapsed,
                    steps_per_second=n * steps * repeats / elapsed,
                )
            )
            e.close()
        (ROOT / "reports/benchmark_events.json").write_text(
            json.dumps(rows, indent=2, ensure_ascii=False) + "\n"
        )
        print(json.dumps(rows[-4:], ensure_ascii=False), flush=True)
