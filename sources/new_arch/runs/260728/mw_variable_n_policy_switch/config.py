"""n=2/5/9 MultiWalker：balanced / curriculum 双策略与双 LLM 切换。"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[5]
RUNNER_MODULE = "scripts.mw.mw_variable_n_policy_switched_rollout"


@dataclass(frozen=True)
class RunConfig:
    n_walkers: int = 9
    episodes: int = 2
    seed: int = 1
    terrain_roughness: float = 1.0
    primary_reduction: float = 0.10
    secondary_reduction: float = 0.45
    llm_model: str = "claude-opus-4-8"
    llm_frequency: int = 100
    llm_step_offset: int = 20
    output_dir: Path = (
        REPO_ROOT / "sources/new_arch/results/260728/mw_variable_n_policy_switch"
    )

    def to_runner_args(self) -> list[str]:
        return [
            "--n-walkers",
            str(self.n_walkers),
            "--episodes",
            str(self.episodes),
            "--seed",
            str(self.seed),
            "--terrain-roughness",
            str(self.terrain_roughness),
            "--primary-reduction",
            str(self.primary_reduction),
            "--secondary-reduction",
            str(self.secondary_reduction),
            "--llm-model",
            self.llm_model,
            "--llm-frequency",
            str(self.llm_frequency),
            "--llm-step-offset",
            str(self.llm_step_offset),
            "--output-dir",
            str(self.output_dir / f"n{self.n_walkers}"),
        ]


def main() -> None:
    config = RunConfig()
    subprocess.run(
        [sys.executable, "-m", RUNNER_MODULE, *config.to_runner_args()],
        check=True,
        cwd=REPO_ROOT,
    )


if __name__ == "__main__":
    main()
