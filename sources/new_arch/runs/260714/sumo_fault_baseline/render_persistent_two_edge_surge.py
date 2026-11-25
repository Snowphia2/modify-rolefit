"""渲染 4x4 SUMO 持续封路双 lane 场景。"""

from __future__ import annotations

import argparse
from datetime import datetime
from importlib import import_module
from pathlib import Path
from typing import Any, cast

import pandas as pd

from mmarl.framework.core.configs.configs import CheckpointConfig
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl_custom.customized_envs.sumo_transient.entrypoint import RenderEntrypoint
from mmarl_custom.customized_envs.sumo_transient.exp_config import SumoTransientConfig
from scripts.sumo.sumo_visual_diagnostics import (
    SumoDiagnosticsCollector,
    build_node_summary,
    build_summary,
    export_visualizations,
)

_persistent = cast(Any, import_module(
    "sources.new_arch.runs.260714.sumo_fault_baseline.persistent_two_edge_surge"
))
BASELINE_CHECKPOINT = _persistent.BASELINE_CHECKPOINT
PersistentTwoEdgeSurgeEnvConfig = _persistent.PersistentTwoEdgeSurgeEnvConfig
PersistentTwoEdgeSurgeEvalEnvConfig = _persistent.PersistentTwoEdgeSurgeEvalEnvConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="导出 SUMO 持续封路双 lane 场景视频")
    parser.add_argument("--frame-stride", type=int, default=5)
    parser.add_argument("--fps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--continuous-rate", type=float, default=2.0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "sources/new_arch/results/260714/sumo_fault_baseline/"
            "persistent_two_edge_surge_render"
        ),
    )
    parser.add_argument("--annotate-frames", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.frame_stride < 1:
        raise ValueError("--frame-stride 必须大于 0")
    if args.fps < 1:
        raise ValueError("--fps 必须大于 0")

    output_dir = args.output_dir / datetime.now().strftime("%y%m%d-%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = SumoTransientConfig(mode=RunMode.RENDER)
    cfg.wandb.enabled = False
    cfg.env_cfg = PersistentTwoEdgeSurgeEnvConfig(continuous_rate=args.continuous_rate)
    cfg.eval_env_cfg = PersistentTwoEdgeSurgeEvalEnvConfig(
        continuous_rate=args.continuous_rate
    )
    cfg.eval_algo_cfg.seed.seed = args.seed
    cfg.eval_algo_cfg.render.use_render = True
    cfg.eval_algo_cfg.render.render_episodes = 1
    cfg.eval_algo_cfg.render.n_render_threads = 1

    entrypoint = RenderEntrypoint(
        experiment=cfg.to_experiment(),
        checkpoint=CheckpointConfig(path=BASELINE_CHECKPOINT),
    )
    entrypoint._new_arch_results_dir = output_dir
    entrypoint._build_runner_with_checkpoint(
        mode="render",
        exp_name="persistent_two_edge_surge",
        checkpoint_path=BASELINE_CHECKPOINT,
    )
    if entrypoint._runner is None:
        raise RuntimeError("SUMO render runner 初始化失败")

    # Collector 直接从 root_env 取帧，绕开默认 SUMO render 返回 None 的链路。
    entrypoint._runner.manual_render = False
    collector = SumoDiagnosticsCollector(frame_stride=args.frame_stride)
    try:
        entrypoint._runner.set_render_collector(collector)
        entrypoint._runner.render("rgb_array")
    finally:
        entrypoint._runner.close()

    metrics_df = pd.DataFrame(collector.rows)
    node_metrics_df = pd.DataFrame(collector.node_rows)
    metrics_df.to_csv(output_dir / "metrics.csv", index=False)
    node_metrics_df.to_csv(output_dir / "node_metrics.csv", index=False)
    build_summary(
        metrics_df,
        checkpoint_path=BASELINE_CHECKPOINT,
        checkpoint_source="sumo_baseline_raw",
    ).to_csv(output_dir / "summary.csv", index=False)
    build_node_summary(node_metrics_df).to_csv(output_dir / "node_summary.csv", index=False)

    videos = export_visualizations(
        collector.frames,
        collector.frame_records,
        output_dir,
        video_format="mp4",
        fps=args.fps,
        annotate=args.annotate_frames,
    )
    print(f"输出目录: {output_dir}")
    print(f"有效视频帧: {len(collector.frames)}")
    if videos:
        print(f"视频文件: {videos[0]}")
    else:
        print("没有采集到有效帧，未生成视频")


if __name__ == "__main__":
    main()
