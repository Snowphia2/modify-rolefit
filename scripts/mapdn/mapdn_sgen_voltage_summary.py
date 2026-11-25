"""
MAPDN sgen 电压汇总脚本

读取 mapdn_visual_diagnostics.py 导出的 sgen_metrics.csv，
汇总每个 sgen 挂载母线电压（local_vm_pu）的 min / max / mean 等统计。

用法：
    uv run python scripts/mapdn/mapdn_sgen_voltage_summary.py \
        --run-dir outputs/mapdn_diag/<run-dir>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="汇总 MAPDN 各 sgen 的电压统计")
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="mapdn_visual_diagnostics 输出目录（包含 sgen_metrics.csv）",
    )
    parser.add_argument(
        "--episode",
        type=int,
        default=None,
        help="只统计指定 episode；默认汇总全部 episode",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="输出 CSV 路径，默认写到 <run-dir>/sgen_voltage_summary.csv",
    )
    parser.add_argument(
        "--export-series",
        action="store_true",
        help="额外导出每个 sgen 的逐步电压时序 CSV",
    )
    return parser.parse_args()


def load_sgen_metrics(run_dir: Path) -> pd.DataFrame:
    sgen_path = run_dir / "sgen_metrics.csv"
    if not sgen_path.exists():
        raise FileNotFoundError(f"缺少文件: {sgen_path}")
    df = pd.read_csv(sgen_path)
    required_columns = {
        "episode_idx",
        "step",
        "sgen_idx",
        "host_bus_id",
        "local_vm_pu",
        "local_violation",
        "local_violation_severity",
    }
    missing = sorted(required_columns - set(df.columns))
    if missing:
        raise ValueError(f"sgen_metrics.csv 缺少字段: {missing}")
    return df


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby(["sgen_idx", "host_bus_id"], as_index=False)
        .agg(
            n_steps=("step", "count"),
            min_vm_pu=("local_vm_pu", "min"),
            max_vm_pu=("local_vm_pu", "max"),
            mean_vm_pu=("local_vm_pu", "mean"),
            std_vm_pu=("local_vm_pu", "std"),
            first_step=("step", "min"),
            last_step=("step", "max"),
            n_violations=("local_violation", "sum"),
            max_violation_severity=("local_violation_severity", "max"),
        )
        .sort_values(["sgen_idx"])
        .reset_index(drop=True)
    )
    summary["voltage_span"] = summary["max_vm_pu"] - summary["min_vm_pu"]
    summary["violation_ratio"] = summary["n_violations"] / summary["n_steps"]
    return summary[
        [
            "sgen_idx",
            "host_bus_id",
            "n_steps",
            "first_step",
            "last_step",
            "min_vm_pu",
            "max_vm_pu",
            "mean_vm_pu",
            "std_vm_pu",
            "voltage_span",
            "n_violations",
            "violation_ratio",
            "max_violation_severity",
        ]
    ]


def build_series(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df[
            [
                "episode_idx",
                "step",
                "sgen_idx",
                "host_bus_id",
                "local_vm_pu",
                "local_violation",
                "local_violation_severity",
                "neighbor_mean_vm_pu",
                "neighbor_min_vm_pu",
            ]
        ]
        .sort_values(["episode_idx", "sgen_idx", "step"])
        .reset_index(drop=True)
    )


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    df = load_sgen_metrics(run_dir)

    if args.episode is not None:
        df = df[df["episode_idx"] == args.episode].copy()
        if df.empty:
            raise ValueError(f"episode_idx={args.episode} 在 {run_dir} 中不存在")

    output_path = args.output or (run_dir / "sgen_voltage_summary.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    summary_df = build_summary(df)
    summary_df.to_csv(output_path, index=False)
    print(f"✓ sgen 电压汇总: {output_path}")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    if args.export_series:
        series_path = run_dir / "sgen_voltage_series.csv"
        series_df = build_series(df)
        series_df.to_csv(series_path, index=False)
        print(f"✓ sgen 电压时序: {series_path}")


if __name__ == "__main__":
    main()
