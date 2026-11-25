"""MAPDN case33 纯规则策略切换基线。

运行：
    uv run python sources/new_arch/runs/260731/mapdn_heuristic_stage_switch_compare/config.py
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[5]
RUNNER_PATH = REPO_ROOT / "scripts/mapdn/mapdn_heuristic_stage_switched_compare.py"


@dataclass(frozen=True)
class CompareConfig:
    episodes: int = 10
    seed: int = 1
    voltage_deviation_threshold: float = 0.05
    min_stage_hold_steps: int = 0
    output_root: Path = REPO_ROOT / "outputs-2609/mapdn_case33_heuristic_stage_switch"

    def resolve_output_dir(self) -> Path:
        return self.output_root / datetime.now().strftime("%y%m%d-%H%M%S")

    def to_runner_args(self, output_dir: Path) -> list[str]:
        return [
            str(RUNNER_PATH),
            "--episodes", str(self.episodes),
            "--seed", str(self.seed),
            "--voltage-deviation-threshold", str(self.voltage_deviation_threshold),
            "--min-stage-hold-steps", str(self.min_stage_hold_steps),
            "--output-dir", str(output_dir),
        ]


def main() -> None:
    config = CompareConfig()
    subprocess.run([sys.executable, *config.to_runner_args(config.resolve_output_dir())], check=True, cwd=REPO_ROOT)


if __name__ == "__main__":
    main()
