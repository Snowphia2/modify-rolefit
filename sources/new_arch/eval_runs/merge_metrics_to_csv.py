#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _load_average_metrics(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    average = data.get("average")
    if not isinstance(average, dict):
        raise ValueError(f"{path} 缺少 average 字段或类型不正确")
    return average


def _pick_label(path: Path, default: str) -> str:
    # metrics.json -> result -> eval_every -> <variant_name>
    if len(path.parents) >= 3:
        return path.parents[2].name or default
    return default


def _merge_to_csv(
    base_metrics: dict[str, Any],
    target_metrics: dict[str, Any],
    base_label: str,
    target_label: str,
    output_path: Path,
) -> None:
    all_keys = sorted(set(base_metrics) | set(target_metrics))
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", base_label, target_label])
        for key in all_keys:
            writer.writerow([key, base_metrics.get(key, ""), target_metrics.get(key, "")])


def main() -> None:
    parser = argparse.ArgumentParser(description="合并两个 metrics.json 的 average 到 CSV")
    parser.add_argument("base_json", type=Path, help="baseline metrics.json 路径")
    parser.add_argument("target_json", type=Path, help="对比 metrics.json 路径")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("merged_average_metrics.csv"),
        help="输出 CSV 路径",
    )
    parser.add_argument("--base-label", type=str, default="", help="baseline 列名")
    parser.add_argument("--target-label", type=str, default="", help="对比列名")
    args = parser.parse_args()

    base_metrics = _load_average_metrics(args.base_json)
    target_metrics = _load_average_metrics(args.target_json)

    base_label = args.base_label or _pick_label(args.base_json, "baseline")
    target_label = args.target_label or _pick_label(args.target_json, "target")

    _merge_to_csv(
        base_metrics,
        target_metrics,
        base_label,
        target_label,
        args.output,
    )


if __name__ == "__main__":
    main()
