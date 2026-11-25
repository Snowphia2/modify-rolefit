"""
MAPDN case33 agent0+4 outage + load rise 复合工况

目标：
- 使用 case33_3min_final
- 固定 agent0 / agent4 动作能力降到 20%（outage_reduction=0.8）
- 叠加轻度 load_add=0.2 扰动
- 继续复用现有 baseline checkpoint
- 保持 baseline 模型观测维度：关闭暂态奖励与扩展观测
"""

from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import hydra
from hydra.core.config_store import ConfigStore
import pandas as pd
from omegaconf import OmegaConf

from mmarl.framework.core.configs.configs import CheckpointConfig, WandbConfig
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
from mmarl.framework.envs.mapdn.mmarl.render import (
    MapdnDiagnosticsCollector,
    MapdnDiagnosticsConfig,
)
from mmarl_custom.customized_envs.mapdn_transient.overrides import LoadAddGridParams
from mmarl_custom.customized_envs.mapdn_transient_curriculum import (
    MapdnTransientCurriculumEnv,
)
from mmarl_custom.customized_envs.mapdn_transient_curriculum.entrypoint import (
    RenderEntrypoint,
)
from mmarl_custom.customized_envs.mapdn_transient_curriculum.exp_config import (
    MapdnCurriculumEvalEnvConfig,
    MapdnTransientCurriculumConfig,
    MapdnTransientCurriculumEnvConfig,
)
from mmarl_custom.customized_envs.mapdn_transient_curriculum.overrides import (
    DisturbanceWindow,
    MapdnGridParams,
)


BASELINE_CHECKPOINT = str(Path(__file__).resolve().parents[5] / "mmarl_models/mapdn_baseline_raw/models")
PROJECT_ROOT = Path(__file__).resolve().parents[5]


class Case33Agent4OutageTrainEnvConfig(MapdnTransientCurriculumEnvConfig):
    """训练环境占位：保持与评估环境相同的基础场景和观测设定。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scenario = "case33_3min_final"
        self.max_cycles = 240
        self.transient_reward_enabled = False
        self.extended_obs_enabled = False


class Case33Agent4OutageEvalEnvConfig(MapdnCurriculumEvalEnvConfig):
    """固定 case33 的 agent0+4 outage 80% + load_add=0.2 复合工况。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scenario = "case33_3min_final"
        self.max_cycles = 240
        self.transient_reward_enabled = False
        self.extended_obs_enabled = False

        window = DisturbanceWindow(trigger_step=60, restore_step=240)
        self.eval_playbook_specs = [
            PlaybookSpec(
                name="load_add_case33_mild",
                impl_id="custom.mapdn.load_add_grid",
                params=LoadAddGridParams(
                    num_groups=2,
                    add_value_min=0.2,
                    add_value_max=0.4,
                    windows=[window],
                    ramp_up_steps=20,
                    hold_steps=160,
                    ramp_down_steps=1,
                ),
            ),
            PlaybookSpec(
                name="agent0_outage_case33",
                impl_id="custom.mapdn.mapdn_grid",
                params=MapdnGridParams(
                    num_load_groups=0,
                    add_value_min=0.0,
                    add_value_max=0.0,
                    outage_agent_indices=[0],
                    outage_reduction=-2.8,
                    windows=[window],
                ),
            ),
            PlaybookSpec(
                name="agent4_outage_case33",
                impl_id="custom.mapdn.mapdn_grid",
                params=MapdnGridParams(
                    num_load_groups=0,
                    add_value_min=0.0,
                    add_value_max=0.0,
                    outage_agent_indices=[4],
                    outage_reduction=-2.8,
                    windows=[window],
                ),
            ),
        ]


@dataclass
class RunConfig(MapdnTransientCurriculumConfig):
    """case33 agent0+4 outage + load rise run 配置。"""

    mode: RunMode = RunMode.EVAL

    env_cfg: Case33Agent4OutageTrainEnvConfig = field(
        default_factory=Case33Agent4OutageTrainEnvConfig
    )
    eval_env_cfg: Case33Agent4OutageEvalEnvConfig = field(
        default_factory=Case33Agent4OutageEvalEnvConfig
    )

    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(
            path=BASELINE_CHECKPOINT,
        )
    )

    export_sgen_diag: bool = False
    sgen_diag_episodes: int = 1
    sgen_diag_output_root: str = "outputs/mapdn_diag"
    sgen_diag_run_name: str = "case33_agent0_agent4_outage_load_rise_sgen"

    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=False,
            project="mmarl-mapdn",
            group="case33-agent0-agent4-outage-load-rise-baseline",
            tags=["mapdn", "case33", "outage", "agent0", "agent4", "load_rise", "baseline"],
            sync_tensorboard=False,
        )
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


def _resolve_output_root(output_root: str) -> Path:
    root = Path(output_root).expanduser()
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    return root.resolve()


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


def _export_sgen_diagnostics(cfg: RunConfig) -> None:
    checkpoint_path = cfg.checkpoint.path
    if not checkpoint_path:
        print("! 跳过 sgen 诊断：checkpoint.path 为空")
        return

    resolved_checkpoint = _normalize_checkpoint_path(checkpoint_path)
    output_root = _resolve_output_root(cfg.sgen_diag_output_root)
    output_dir = output_root / (
        f"{datetime.now().strftime('%y%m%d-%H%M%S')}-{cfg.sgen_diag_run_name}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    render_cfg = OmegaConf.to_object(cfg)
    if not isinstance(render_cfg, RunConfig):
        raise TypeError(f"无法将 Hydra cfg 转回 RunConfig: {type(render_cfg)!r}")
    render_cfg.mode = RunMode.RENDER
    render_cfg.wandb.enabled = False
    render_cfg.eval_algo_cfg.render.use_render = True
    render_cfg.eval_algo_cfg.render.render_episodes = cfg.sgen_diag_episodes
    render_cfg.eval_algo_cfg.render.n_render_threads = 1

    experiment = render_cfg.to_experiment()
    checkpoint = CheckpointConfig(path=str(resolved_checkpoint))
    entrypoint = RenderEntrypoint(experiment=experiment, checkpoint=checkpoint)
    entrypoint._new_arch_results_dir = output_dir
    entrypoint._build_runner_with_checkpoint(
        mode="render",
        exp_name=cfg.sgen_diag_run_name,
        checkpoint_path=str(resolved_checkpoint),
    )

    if entrypoint._runner is None:
        raise RuntimeError("runner 初始化失败")

    collector = MapdnDiagnosticsCollector(MapdnDiagnosticsConfig(record_lines=False))
    entrypoint._runner.set_render_collector(collector)
    _disable_pyglet_render(entrypoint._runner)

    print(
        f"开始导出 sgen 诊断: episodes={cfg.sgen_diag_episodes}, "
        f"checkpoint={resolved_checkpoint}"
    )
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

    focus_df = summary_df[summary_df["sgen_idx"].isin([0, 1, 4, 5])]
    print(f"sgen 诊断输出目录: {output_dir}")
    print(f"  - sgen_metrics.csv: {sgen_path}")
    print(f"  - sgen_voltage_summary.csv: {summary_path}")
    print(f"  - sgen_voltage_series.csv: {series_path}")
    print("sgen 电压汇总:")
    if focus_df.empty:
        print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    else:
        print(focus_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数：一行调用即可运行。"""
    MapdnTransientCurriculumEnv.run(cfg)
    if cfg.mode == RunMode.EVAL and cfg.export_sgen_diag:
        _export_sgen_diagnostics(cfg)


if __name__ == "__main__":
    main()
