"""MultiWalker 中等强度 compare 的可编辑运行配置。

运行：
    uv run python sources/new_arch/runs/260725/mw_compare_moderate/config.py
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]
RUNNER_MODULE = "scripts.mw.mw_llm_stage_switched_compare_runner"
CONSENSUS_RUNNER_MODULE = "scripts.mw.mw_llm_consensus_stage_switched_rollout"


@dataclass(frozen=True)
class CompareConfig:
    episodes: int = 2
    seed: int = 1
    pair: str = "random"

    baseline_variants: tuple[str, ...] = (
        "mappo",
    )
    llm_models: tuple[str, ...] = (
        "claude-opus-4-8",
    )
    """
    baseline_variants: tuple[str, ...] = (
        "mappo",
        "happo",
        "hasac",
    )
    llm_models: tuple[str, ...] = (
        "gpt-5.6-sol",
        "DeepSeek-V4-Pro",
        "claude-sonnet-5",
        "claude-opus-4-8",
    )
    """

    terrain_roughness: float = 1.6
    primary_reduction: float = 0.15
    secondary_reduction: float = 0.40

    llm_frequency: int = 250
    llm_trigger_mode: str = "off"

    disable_role_llm: bool = False
    disable_stage_switch_llm: bool = False
    enable_heuristic: bool = False
    enable_consensus_scheduler: bool = False
    consensus_llm_model: str | None = None
    consensus_save_video: bool = False
    heuristic_frequency: int = 250
    heuristic_step_offset: int = 20

    output_dir: Path = REPO_ROOT / "outputs/mw_compare_moderate1"

    def to_runner_args(self) -> list[str]:
        return [
            "--episodes",
            str(self.episodes),
            "--seed",
            str(self.seed),
            "--pair",
            self.pair,
            "--balanced-variants",
            *self.baseline_variants,
            "--llm-models",
            *self.llm_models,
            "--terrain-roughness",
            str(self.terrain_roughness),
            "--primary-reduction",
            str(self.primary_reduction),
            "--secondary-reduction",
            str(self.secondary_reduction),
            "--llm-frequency",
            str(self.llm_frequency),
            "--llm-trigger-mode",
            self.llm_trigger_mode,
            *( ["--disable-role-llm"] if self.disable_role_llm else [] ),
            *( ["--disable-stage-switch-llm"] if self.disable_stage_switch_llm else [] ),
            *( ["--enable-heuristic"] if self.enable_heuristic else [] ),
            "--heuristic-frequency",
            str(self.heuristic_frequency),
            "--heuristic-step-offset",
            str(self.heuristic_step_offset),
            "--output-dir",
            str(self.output_dir),
        ]


    def to_consensus_runner_args(self) -> list[str]:
        """构造独立共识基线的 rollout 参数，不向既有 CompareRunner 透传未知开关。"""
        if not self.llm_models and self.consensus_llm_model is None:
            raise ValueError("启用共识基线时，至少配置一个 llm_models 或 consensus_llm_model")

        model = self.consensus_llm_model or self.llm_models[0]
        args = [
            "--episodes",
            str(self.episodes),
            "--seed",
            str(self.seed),
            "--pair",
            self.pair,
            "--terrain-roughness",
            str(self.terrain_roughness),
            "--primary-reduction",
            str(self.primary_reduction),
            "--secondary-reduction",
            str(self.secondary_reduction),
            "--llm-model",
            model,
            "--llm-frequency",
            str(self.llm_frequency),
            "--llm-trigger-mode",
            self.llm_trigger_mode,
            "--output-dir",
            str(self.output_dir / f"llm_consensus__{model}"),
        ]
        if not self.consensus_save_video:
            args.append("--no-save-video")
        return args



def merge_consensus_summary_into_batch(output_dir: Path, summary_path: Path) -> None:
    """将共识 rollout 按与 CompareRunner 相同的指标列合并进 batch 汇总。"""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary_json = output_dir / "batch_summary.json"
    if not summary_json.exists():
        raise FileNotFoundError(f"未找到 compare 汇总：{summary_json}")

    rows = [
        row
        for row in json.loads(summary_json.read_text(encoding="utf-8"))
        if row["method"] != summary["method"]
    ]
    rows.append(
        {
            "method": summary["method"],
            "family": summary["family"],
            "algo": summary["algo"],
            "checkpoint": summary["checkpoint"],
            "llm_model": summary["llm_model"],
            "llm_base_url": summary["llm_base_url"],
            "sr_rate": summary["sr_rate"],
            "ltsr_rate": summary["ltsr_rate"],
            "mean_reward": summary["mean_reward"],
            "mean_steps": summary["mean_steps"],
            "mean_package_dx": summary["mean_package_dx"],
            "mean_max_abs_package_angle_deg": summary[
                "mean_max_abs_package_angle_deg"
            ],
            "survival_at_500": summary["survival_at_500"],
            "survival_at_600": summary["survival_at_600"],
            "survival_at_700": summary["survival_at_700"],
            "survival_at_800": summary["survival_at_800"],
            "angle_stable_ratio_at_500_5deg": summary[
                "angle_stable_ratio_at_500_5deg"
            ],
            "angle_stable_ratio_at_600_5deg": summary[
                "angle_stable_ratio_at_600_5deg"
            ],
            "angle_stable_ratio_at_700_5deg": summary[
                "angle_stable_ratio_at_700_5deg"
            ],
            "angle_stable_ratio_at_800_5deg": summary[
                "angle_stable_ratio_at_800_5deg"
            ],
            "mean_llm_switches": summary["mean_llm_switches"],
            "output_dir": str(summary_path.parent),
        }
    )
    summary_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output_dir / "batch_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# MultiWalker Batch Compare",
        "",
        "| method | family | algo | SR | LTSR | S@500 | S@600 | S@700 | S@800 | A<5@500 | A<5@600 | A<5@700 | A<5@800 | mean reward | mean steps | mean dx | mean max angle | mean llm switches |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['method']} | {row['family']} | {row['algo']} | "
            f"{row['sr_rate']:.3f} | {row['ltsr_rate']:.3f} | "
            f"{row['survival_at_500']:.3f} | {row['survival_at_600']:.3f} | "
            f"{row['survival_at_700']:.3f} | {row['survival_at_800']:.3f} | "
            f"{row['angle_stable_ratio_at_500_5deg']:.3f} | "
            f"{row['angle_stable_ratio_at_600_5deg']:.3f} | "
            f"{row['angle_stable_ratio_at_700_5deg']:.3f} | "
            f"{row['angle_stable_ratio_at_800_5deg']:.3f} | "
            f"{row['mean_reward']:.3f} | {row['mean_steps']:.1f} | "
            f"{row['mean_package_dx']:.3f} | "
            f"{row['mean_max_abs_package_angle_deg']:.3f} | "
            f"{row['mean_llm_switches']:.3f} |"
        )
    (output_dir / "batch_summary.md").write_text(chr(10).join(lines), encoding="utf-8")


def main() -> None:
    config = CompareConfig()
    subprocess.run(
        [sys.executable, "-m", RUNNER_MODULE, *config.to_runner_args()],
        check=True,
        cwd=REPO_ROOT,
    )
    if config.enable_consensus_scheduler:
        subprocess.run(
            [
                sys.executable,
                "-m",
                CONSENSUS_RUNNER_MODULE,
                *config.to_consensus_runner_args(),
            ],
            check=True,
            cwd=REPO_ROOT,
        )
        model = config.consensus_llm_model or config.llm_models[0]
        merge_consensus_summary_into_batch(
            config.output_dir,
            config.output_dir / f"llm_consensus__{model}" / "summary.json",
        )


if __name__ == "__main__":
    main()
