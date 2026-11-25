"""按当前 agent4_outage 场景配置跑单独的 RENDER，并导出 sgen 电压诊断。"""

from __future__ import annotations

import argparse
import importlib.util
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from mmarl.framework.core.configs.configs import CheckpointConfig
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.envs.mapdn.mmarl.render import (
    MapdnDiagnosticsCollector,
    MapdnDiagnosticsConfig,
)
from mmarl_custom.customized_envs.mapdn_transient_curriculum.entrypoint import (
    RenderEntrypoint,
)



PROJECT_ROOT = Path(__file__).resolve().parents[5]
CONFIG_PATH = Path(__file__).with_name("config.py")


def _load_run_config_cls() -> type:
    spec = importlib.util.spec_from_file_location("agent4_outage_config", CONFIG_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载配置文件: {CONFIG_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    run_config_cls = getattr(module, "RunConfig", None)
    if run_config_cls is None:
        raise AttributeError(f"{CONFIG_PATH} 中未找到 RunConfig")
    return run_config_cls


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="导出当前 agent4_outage 场景的 sgen 诊断")
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="render episode 数，默认 1",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/mapdn_diag"),
        help="输出根目录，默认 outputs/mapdn_diag",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="case33_agent0_agent4_outage_load_rise_sgen",
        help="输出目录名后缀",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="可选：覆盖 config.py 里的 checkpoint.path",
    )
    return parser.parse_args()


def _resolve_output_root(output_root: Path) -> Path:
    if output_root.is_absolute():
        return output_root
    return (PROJECT_ROOT / output_root).resolve()


def _normalize_checkpoint_path(path_str: str) -> Path:
    path = Path(path_str).expanduser()
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"checkpoint 不存在: {path}")

    if path.is_file():
        return path.resolve()

    candidates = [path / "models", path / "train" / "models", path]
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir() and any(candidate.glob("*.pt")):
            return candidate.resolve()

    raise FileNotFoundError(f"在 {path} 及其 models/ 子目录下都找不到 *.pt 文件")


def _disable_pyglet_render(runner: Any) -> None:
    envs = getattr(runner, "envs", None)
    if envs is None:
        return

    def _noop_render(*_args: Any, **_kwargs: Any) -> None:
        return None

    inner_envs = getattr(envs, "envs", None) or [envs]
    for inner in inner_envs:
        if hasattr(inner, "render"):
            try:
                inner.render = _noop_render  # type: ignore[method-assign]
            except (AttributeError, TypeError):
                pass
        lib = getattr(inner, "library_env", None)
        if lib is not None and hasattr(lib, "render"):
            try:
                lib.render = _noop_render  # type: ignore[method-assign]
            except (AttributeError, TypeError):
                pass
        root = getattr(inner, "root_env", None)
        if root is not None and hasattr(root, "render"):
            try:
                root.render = _noop_render  # type: ignore[method-assign]
            except (AttributeError, TypeError):
                pass


def _build_sgen_summary(sgen_df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        sgen_df.groupby(["sgen_idx", "host_bus_id"], as_index=False)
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


def _build_output_dir(output_root: Path, run_name: str) -> Path:
    timestamp = datetime.now().strftime("%y%m%d-%H%M%S")
    return output_root / f"{timestamp}-{run_name}"


def main() -> None:
    args = parse_args()
    if args.episodes < 1:
        raise ValueError("--episodes 必须大于 0")

    run_config_cls = _load_run_config_cls()
    cfg = run_config_cls(mode=RunMode.RENDER)
    cfg.wandb.enabled = False
    cfg.eval_algo_cfg.render.use_render = True
    cfg.eval_algo_cfg.render.render_episodes = args.episodes
    cfg.eval_algo_cfg.render.n_render_threads = 1

    checkpoint_path = args.checkpoint or cfg.checkpoint.path
    if not checkpoint_path:
        raise ValueError("checkpoint.path 为空，请通过 --checkpoint 指定")
    resolved_checkpoint = _normalize_checkpoint_path(checkpoint_path)

    output_root = _resolve_output_root(args.output_root)
    output_dir = _build_output_dir(output_root, args.run_name)
    output_dir.mkdir(parents=True, exist_ok=True)

    experiment = cfg.to_experiment()
    checkpoint = CheckpointConfig(path=str(resolved_checkpoint))
    entrypoint = RenderEntrypoint(experiment=experiment, checkpoint=checkpoint)
    entrypoint._new_arch_results_dir = output_dir
    entrypoint._build_runner_with_checkpoint(
        mode="render",
        exp_name=args.run_name,
        checkpoint_path=str(resolved_checkpoint),
    )

    if entrypoint._runner is None:
        raise RuntimeError("runner 初始化失败")

    collector = MapdnDiagnosticsCollector(MapdnDiagnosticsConfig(record_lines=False))
    entrypoint._runner.set_render_collector(collector)
    _disable_pyglet_render(entrypoint._runner)

    print(f"开始 render sgen 诊断: episodes={args.episodes}")
    print(f"checkpoint: {resolved_checkpoint}")
    print(f"输出目录: {output_dir}")
    entrypoint._runner.render("rgb_array")

    try:
        results = collector.get_results()
    finally:
        if entrypoint._runner is not None:
            try:
                if (
                    hasattr(entrypoint._runner, "eval_envs")
                    and entrypoint._runner.eval_envs is not None
                ):
                    entrypoint._runner.eval_envs.close()
            finally:
                entrypoint._runner.close()

    sgen_df = pd.DataFrame(results["sgen_rows"])
    if sgen_df.empty:
        raise RuntimeError("sgen 诊断为空：collector 没有采到任何 sgen_rows")

    sgen_path = output_dir / "sgen_metrics.csv"
    sgen_df.to_csv(sgen_path, index=False)

    summary_df = _build_sgen_summary(sgen_df)
    summary_path = output_dir / "sgen_voltage_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    series_df = (
        sgen_df[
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
    series_path = output_dir / "sgen_voltage_series.csv"
    series_df.to_csv(series_path, index=False)

    print("sgen 电压汇总:")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"  - sgen_metrics.csv: {sgen_path}")
    print(f"  - sgen_voltage_summary.csv: {summary_path}")
    print(f"  - sgen_voltage_series.csv: {series_path}")


if __name__ == "__main__":
    main()
