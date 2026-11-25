"""IEEE39 单场景 MAPPO 训练配置，复用 Fast-OM 的原生训练入口。"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


RUN_DIR = Path(__file__).resolve().parent
REPO_ROOT = RUN_DIR.parents[4]
FAST_OM_DIR = REPO_ROOT / "packages" / "fast-om"
SCENARIO_PATH = RUN_DIR / "scenario.json"
FAULT_MANIFEST = FAST_OM_DIR / "openmodelica_vsg/build/marl_fault/manifest.json"
OUTPUT_ROOT = REPO_ROOT / "sources/new_arch/results" / RUN_DIR.parent.name / RUN_DIR.name
REWARD_METHODS = ("mappo_tracking", "mappo_frequency_recovery", "mappo_frequency_recovery_rocof")


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 100800
    seed: int = 7
    rollout_steps: int = 128
    batch_size: int = 128
    hidden_dim: int = 64
    gamma: float = 0.99
    method: str = "mappo_tracking"

    def resolve_output_dir(self) -> Path:
        stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%H%M%S-%f")
        return OUTPUT_ROOT / self.method / f"seed{self.seed}-{stamp}"

    def to_runner_args(self, output_dir: Path) -> list[str]:
        if self.method == "mappo_tracking":
            entrypoint = ["-m", "vsg_bench.train_mappo"]
        else:
            entrypoint = [str(RUN_DIR / "train_reward.py"), self.method]
        return [
            *entrypoint, str(SCENARIO_PATH),
            "--method", "mappo_tracking",
            "--steps", str(self.steps),
            "--seed", str(self.seed),
            "--rollout", str(self.rollout_steps),
            "--batch", str(self.batch_size),
            "--hidden-dim", str(self.hidden_dim),
            "--gamma", str(self.gamma),
            "--information-mode", "legacy",
            "--electrical-backend", "python",
            "--output", str(output_dir),
        ]


def main() -> None:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=defaults.steps, help="联合环境步数")
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument(
        "--method", choices=REWARD_METHODS, default=defaults.method,
        help="保持基础观测并选择频率跟踪、频率回稳或频率回稳加 RoCoF 奖励",
    )
    parser.add_argument("--dry-run", action="store_true", help="打印下层命令，不启动训练")
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps 必须为正整数")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed 必须在 0 到 2**32-1 范围内")

    config = TrainConfig(steps=args.steps, seed=args.seed, method=args.method)
    command = [sys.executable, *config.to_runner_args(config.resolve_output_dir())]
    if args.dry_run:
        print(f"cd {shlex.quote(str(FAST_OM_DIR))}")
        print(shlex.join(command))
        return

    if not FAULT_MANIFEST.is_file():
        parser.error(
            f"缺少 IEEE39 故障矩阵清单 {FAULT_MANIFEST}。"
            "请先按同目录 README 准备矩阵。"
        )

    env = os.environ.copy()
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    print(shlex.join(command), flush=True)
    subprocess.run(command, cwd=FAST_OM_DIR, env=env, check=True)


if __name__ == "__main__":
    main()
