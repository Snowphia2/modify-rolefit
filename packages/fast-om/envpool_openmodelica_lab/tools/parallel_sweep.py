"""环境数、线程数、进程数的同步完整结果传递基准。"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import sys
import time
import traceback
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor/envpool"))
import envpool
import numpy as np


def make(task, n, threads, phase):
    e = envpool.make_gymnasium(
        task,
        num_envs=n,
        num_threads=threads,
        horizon_s=30,
        survival_only=True,
        fault_on=0.08 if phase == "events" else 10.0,
        durations=[0.07],
        seed=42,
    )
    action = np.zeros((n, *e.action_space.shape))
    e.reset()
    for _ in range(24):
        validate(e.step(action))
    return e, action


def validate(result):
    obs, reward, term, trunc, info = result
    if info["solver_error"].any() or info["invalid_transition"].any():
        raise RuntimeError("出现无效仿真结果")
    if term.any() or trunc.any() or not np.isfinite(obs).all():
        raise RuntimeError("测量区间发生回合结束或无效观测")


def worker(conn, task, n, threads, phase):
    try:
        e, action = make(task, n, threads, phase)
        conn.send(("ready", os.getpid()))
        while True:
            cmd = conn.recv()
            if cmd == "close":
                break
            if cmd == "reset":
                e.reset()
                conn.send(("reset", None))
            elif cmd == "step":
                result = e.step(action)
                validate(result)
                # 传回完整结果，包含 critic、电气状态与诊断；计入进程通信成本。
                conn.send(("result", result))
        e.close()
    except BaseException:
        conn.send(("error", traceback.format_exc()))
    finally:
        conn.close()


def receive(conn, expected):
    if not conn.poll(120):
        raise TimeoutError("子进程超过 120 秒未返回")
    kind, payload = conn.recv()
    if kind != expected:
        raise RuntimeError(str(payload))
    return payload


def measure(task, n, processes, threads, phase, steps, repeats):
    started = time.perf_counter()
    children = []
    conns = []
    e = None
    try:
        if processes == 1:
            e, action = make(task, n, threads, phase)
        else:
            ctx = mp.get_context("spawn")
            for _ in range(processes):
                parent, child = ctx.Pipe()
                proc = ctx.Process(
                    target=worker, args=(child, task, n // processes, threads, phase)
                )
                proc.start()
                child.close()
                children.append(proc)
                conns.append(parent)
            for conn in conns:
                receive(conn, "ready")
        startup = time.perf_counter() - started
        durations = []
        latency = []
        for _ in range(repeats):
            if e is not None:
                e.reset()
            else:
                for conn in conns:
                    conn.send("reset")
                for conn in conns:
                    receive(conn, "reset")
            begin = time.perf_counter()
            for __ in range(steps):
                tick = time.perf_counter()
                if e is not None:
                    validate(e.step(action))
                else:
                    for conn in conns:
                        conn.send("step")
                    for conn in conns:
                        receive(conn, "result")
                latency.append(time.perf_counter() - tick)
            durations.append(time.perf_counter() - begin)
        rates = [n * steps / d for d in durations]
        return dict(
            task=task,
            phase=phase,
            total_envs=n,
            processes=processes,
            envs_per_process=n // processes,
            threads_per_process=threads,
            total_worker_threads=processes * threads,
            steps_per_repeat=steps,
            repeats=repeats,
            seconds=durations,
            throughput_median=float(np.median(rates)),
            throughput_min=min(rates),
            throughput_max=max(rates),
            batch_latency_p50_ms=float(np.percentile(latency, 50) * 1000),
            batch_latency_p95_ms=float(np.percentile(latency, 95) * 1000),
            startup_seconds=startup,
            transfer="同进程 NumPy 缓冲" if processes == 1 else "multiprocessing Pipe 完整结果",
        )
    finally:
        if e is not None:
            e.close()
        for conn in conns:
            try:
                conn.send("close")
            except (OSError, EOFError):
                pass
        for proc in children:
            proc.join(10)
            if proc.is_alive():
                proc.terminate()
                proc.join()
        for conn in conns:
            conn.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--tasks", nargs="+", default=["VSG39Fault-v0", "VSG118Fault-v0", "VSG118TwoFault-v0"]
    )
    p.add_argument("--output", default="parallel_sweep")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    target = ROOT / "reports" / f"{args.output}.json"
    rows = json.loads(target.read_text())["results"] if args.resume and target.exists() else []
    cases = []
    for n in [1, 4, 16, 64]:
        for t in [1, 2, 4, 8, 16]:
            if t <= n:
                cases.append((n, 1, t))
    # 同总环境数、同总工作线程数对比线程池和多个进程。
    for n in [16, 64]:
        for processes in [2, 4]:
            for threads in [1, 2, 4, 8]:
                if processes * threads <= 16:
                    cases.append((n, processes, threads))
    metadata = dict(
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        cpu_model=platform.processor(),
        logical_cpus=os.cpu_count(),
        max_worker_threads=16,
        blas_threads=1,
        integration_dt=0.001,
        decision_dt=0.01,
        phases={
            "steady": "仿真 0～0.24 秒，故障在 10 秒",
            "events": "仿真 0～0.24 秒，0.08 秒施加故障、0.15 秒发出开断命令",
        },
        startup_and_reset_in_timing=False,
        policy_inference_in_timing=False,
        synchronized_batches=True,
        full_diagnostic_outputs=True,
    )
    completed = {
        (r["task"], r["phase"], r["total_envs"], r["processes"], r["threads_per_process"])
        for r in rows
    }
    for task in args.tasks:
        for phase in ["steady", "events"]:
            for n, processes, threads in cases:
                key = (task, phase, n, processes, threads)
                if key in completed:
                    continue
                row = measure(task, n, processes, threads, phase, 24, 3)
                rows.append(row)
                temp = target.with_suffix(".tmp")
                temp.write_text(
                    json.dumps(dict(metadata=metadata, results=rows), indent=2, ensure_ascii=False)
                    + "\n"
                )
                temp.replace(target)
                print(
                    json.dumps(
                        {
                            k: row[k]
                            for k in [
                                "task",
                                "phase",
                                "total_envs",
                                "processes",
                                "threads_per_process",
                                "throughput_median",
                                "batch_latency_p95_ms",
                            ]
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
    print(f"完成 {len(rows)} 个配置", flush=True)


if __name__ == "__main__":
    main()
