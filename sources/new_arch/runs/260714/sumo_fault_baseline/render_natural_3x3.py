"""渲染自然 3x3 SUMO 场景，并稳定导出 MAPPO baseline 视频。"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from mmarl.framework.core.configs.configs import CheckpointConfig
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl_custom.customized_envs.sumo_multi_scale.entrypoint import RenderEntrypoint
from mmarl_custom.customized_envs.sumo_multi_scale.exp_config import (
    SumoMultiScaleConfig,
    SumoMultiScaleEnvConfig,
    SumoMultiScaleEvalEnvConfig,
    SumoSceneScale,
)
from scripts.sumo.sumo_visual_diagnostics import (
    SumoDiagnosticsCollector,
    build_node_summary,
    build_summary,
    export_visualizations,
)


BASELINE_CHECKPOINT = "/root/2512-mmarl/mmarl_models/sumo_variant_3x3_baseline/models"
DEFAULT_NUM_SECONDS = 30_030  # delta_time=30 时恰为 1000 个控制步


@dataclass
class Natural3x3EnvConfig(SumoMultiScaleEnvConfig):
    """无 playbook 的自然 3x3 场景。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.playbook_specs = []
        self.eval_playbook_specs = []



class Natural3x3EvalEnvConfig(SumoMultiScaleEvalEnvConfig):
    """无 playbook 的自然 3x3 评估场景。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.playbook_specs = []
        self.eval_playbook_specs = []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="导出自然 3x3 SUMO baseline 视频")
    parser.add_argument(
        "--num-seconds",
        type=int,
        default=DEFAULT_NUM_SECONDS,
        help="仿真总秒数，默认 30030（1000 个控制步）",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=5,
        help="每隔多少控制步采一帧，默认 5",
    )
    parser.add_argument("--fps", type=int, default=4, help="视频帧率，默认 4")
    parser.add_argument("--seed", type=int, default=1, help="SUMO 随机种子")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("sources/new_arch/results/260714/sumo_fault_baseline/natural_3x3_render"),
        help="视频和诊断数据的输出根目录",
    )
    parser.add_argument(
        "--annotate-frames",
        action="store_true",
        help="在视频左上角标注控制步和交通指标",
    )
    return parser.parse_args()


def build_output_dir(output_root: Path) -> Path:
    timestamp = datetime.now().strftime("%y%m%d-%H%M%S")
    return output_root / timestamp


def main() -> None:
    args = parse_args()
    if args.num_seconds < 60:
        raise ValueError("--num-seconds 至少为 60")
    if args.frame_stride < 1:
        raise ValueError("--frame-stride 必须大于 0")
    if args.fps < 1:
        raise ValueError("--fps 必须大于 0")

    output_dir = build_output_dir(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = SumoMultiScaleConfig(mode=RunMode.RENDER)
    cfg.wandb.enabled = False
    cfg.env_cfg = Natural3x3EnvConfig(
        scale=SumoSceneScale.MEDIUM_3x3,
        extended_obs_enabled=False,
        transient_reward_enabled=False,
        num_seconds=args.num_seconds,
    )
    cfg.eval_env_cfg = Natural3x3EvalEnvConfig(
        scale=SumoSceneScale.MEDIUM_3x3,
        extended_obs_enabled=False,
        transient_reward_enabled=False,
        num_seconds=args.num_seconds,
    )
    for env_cfg in (cfg.env_cfg, cfg.eval_env_cfg):
        env_cfg.max_cycles = max(1, (env_cfg.num_seconds // env_cfg.delta_time) - 1)

    cfg.eval_algo_cfg.seed.seed = args.seed
    cfg.eval_algo_cfg.render.use_render = True
    cfg.eval_algo_cfg.render.render_episodes = 1
    cfg.eval_algo_cfg.render.n_render_threads = 1

    checkpoint = CheckpointConfig(path=BASELINE_CHECKPOINT)
    entrypoint = RenderEntrypoint(experiment=cfg.to_experiment(), checkpoint=checkpoint)
    entrypoint._new_arch_results_dir = output_dir
    entrypoint._build_runner_with_checkpoint(
        mode="render",
        exp_name="natural_3x3_baseline",
        checkpoint_path=BASELINE_CHECKPOINT,
    )

    if entrypoint._runner is None:
        raise RuntimeError("SUMO render runner 初始化失败")

    # 基础 runner 的自动 render 每步都会抓 3200x1800 帧；由 collector 按 stride 采集即可。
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
        checkpoint_source="sumo_variant_3x3_baseline",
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
    print(f"采集步数: {len(collector.rows)}")
    print(f"有效视频帧: {len(collector.frames)}")
    if videos:
        print(f"视频文件: {videos[0]}")
    else:
        print("没有采集到有效帧，未生成视频")


if __name__ == "__main__":
    main()
