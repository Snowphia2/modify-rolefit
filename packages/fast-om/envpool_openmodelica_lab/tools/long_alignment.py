"""原生故障时刻的长轨迹对拍，逐步比较并保留终止与重置行为。"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_alignment import ERRORS, run_alignment
from threadpoolctl import threadpool_limits

parser = argparse.ArgumentParser()
parser.add_argument(
    "--tasks", nargs="+", default=["VSG39Fault-v0", "VSG118Fault-v0", "VSG118TwoFault-v0"]
)
parser.add_argument("--steps", nargs="+", type=float, default=[0.001, 0.0001])
parser.add_argument("--output", default="long_alignment")
args = parser.parse_args()
records = []
with threadpool_limits(1):
    for task in args.tasks:
        for h in args.steps:
            ERRORS.clear()
            start = time.perf_counter()
            done = run_alignment(
                task, h=h, horizon=30, on=10, durations=(0, 0.3, 0.7), survival=True
            )
            record = dict(
                task=task,
                h=h,
                horizon_s=30,
                decision_steps=3000,
                environments=3,
                finished=done.tolist(),
                seconds=time.perf_counter() - start,
                max_absolute_errors=dict(ERRORS),
            )
            records.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
            (ROOT / f"reports/{args.output}.json").write_text(json.dumps(records, indent=2) + "\n")
