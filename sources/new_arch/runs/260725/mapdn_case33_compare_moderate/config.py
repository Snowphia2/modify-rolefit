"""MAPDN case33 中等强度 compare 的可编辑运行配置。

运行：
    uv run python sources/new_arch/runs/260725/mapdn_case33_compare_moderate/config.py
"""

from __future__ import annotations

import subprocess
from datetime import datetime
import sys
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[5]
RUNNER_PATH = REPO_ROOT / "scripts/mapdn/mapdn_llm_stage_switched_compare_runner.py"
CONSENSUS_PATH = REPO_ROOT / "scripts/mapdn/mapdn_llm_consensus_stage_switched_rollout.py"

def as_cli_values(values: str | tuple[str, ...]) -> list[str]:
    """Accept a redistribution model name or multiple names in the editable config."""
    return [values] if isinstance(values, str) else list(values)



@dataclass(frozen=True)
class CompareConfig:
    episodes: int = 1
    # 所有方法和 episode 共用；改变它会改变环境 reset 时的随机初始工况。
    seed: int = 1
    llm_fire_steps: str = "60,100,140,180,220"
    include_without_role_llm: bool = False
    include_without_stage_switch_llm: bool = False
    # 纯规则基线：不调用 LLM，按全网越限母线数选择 balanced/redistribution/stabilization。
    include_heuristic_stage_switch: bool = True
    heuristic_voltage_deviation_threshold: float = 0.05
    static_variants = "balanced"
    llm_models = "claude-opus-4-8"
    
    """
    static_variants: tuple[str, ...] = ("balanced", "happo", "hasac")
    llm_models: tuple[str, ...] = (
        "gpt-5.6-sol",
        "DeepSeek-V4-Pro",
        "claude-sonnet-5",
        "claude-opus-4-8",
    )
    """

    # redistribution 阶段：load rise
    single_load_add_min: float = 0.3
    single_load_add_max: float = 0.5

    # stabilization 阶段：更强 load rise + agent0/4 action gain
    double_load_add_min: float = 0.5
    double_load_add_max: float = 0.7
    double_action_reduction: float = -2.0

    enable_consensus_scheduler: bool = False
    consensus_llm_model: str | None = None

    output_root: Path = REPO_ROOT / "outputs-2609/mapdn_case33_compare_moderate"

    def resolve_output_dir(self) -> Path:
        stamp = datetime.now().strftime("%y%m%d-%H%M%S")
        return self.output_root / stamp

    def to_runner_args(self, output_dir: Path) -> list[str]:
        return [
            str(RUNNER_PATH),
            "--episodes",
            str(self.episodes),
            "--seed",
            str(self.seed),
            "--static-variants",
            *as_cli_values(self.static_variants),
            "--llm-models",
            *as_cli_values(self.llm_models),
            "--llm-fire-steps",
            self.llm_fire_steps,
            *(["--include-without-role-llm"] if self.include_without_role_llm else []),
            *(["--include-without-stage-switch-llm"] if self.include_without_stage_switch_llm else []),
            *(
                ["--include-heuristic-stage-switch"]
                if self.include_heuristic_stage_switch
                else ["--no-include-heuristic-stage-switch"]
            ),
            "--heuristic-voltage-deviation-threshold",
            str(self.heuristic_voltage_deviation_threshold),
            "--redistribution-load-add-min",
            str(self.single_load_add_min),
            "--redistribution-load-add-max",
            str(self.single_load_add_max),
            "--stabilization-load-add-min",
            str(self.double_load_add_min),
            "--stabilization-load-add-max",
            str(self.double_load_add_max),
            "--stabilization-action-reduction",
            str(self.double_action_reduction),
            "--output-dir",
            str(output_dir),
        ]


    def to_consensus_args(self, output_dir: Path) -> list[str]:
        models = as_cli_values(self.llm_models)
        model = self.consensus_llm_model or models[0]
        return [
            str(CONSENSUS_PATH), "--episodes", str(self.episodes), "--seed", str(self.seed),
            "--llm-model", model, "--llm-fire-steps", self.llm_fire_steps,
            "--redistribution-load-add-min", str(self.single_load_add_min),
            "--redistribution-load-add-max", str(self.single_load_add_max),
            "--stabilization-load-add-min", str(self.double_load_add_min),
            "--stabilization-load-add-max", str(self.double_load_add_max),
            "--stabilization-action-reduction", str(self.double_action_reduction),
            "--output-dir", str(output_dir / f"llm_consensus__{model}"),
        ]


def main() -> None:
    config = CompareConfig()
    output_dir = config.resolve_output_dir()
    subprocess.run([sys.executable, *config.to_runner_args(output_dir)], check=True, cwd=REPO_ROOT)
    if config.enable_consensus_scheduler:
        subprocess.run([sys.executable, *config.to_consensus_args(output_dir)], check=True, cwd=REPO_ROOT)


if __name__ == "__main__":
    main()
