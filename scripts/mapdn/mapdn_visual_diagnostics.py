"""
MAPDN 可视化诊断脚本

加载已训练的 MAPDN checkpoint，跑指定 episode，把每步每节点 / 每步每 sgen / 每步每线路 /
整体 / 整轮汇总 共 5 张 CSV 落到 outputs 目录。

设计：
- 框架层只放 collector（packages/.../mmarl/render/）；本脚本只做 CLI 编排和 CSV 落盘
- 走 RenderEntrypoint 的"手动注入 collector"路径（与 sumo_visual_diagnostics 一致）
- 输出目录命名风格与 sumo 对齐：outputs/mapdn_diag/{时间戳}-{name}/

用法：
    uv run python scripts/mapdn/mapdn_visual_diagnostics.py \\
        --scenario case33_3min_final \\
        --checkpoint <path> \\  (mmarl_models/mapdn_baseline_raw)
        --episodes 1 \\
        --output-dir outputs/mapdn_diag/smoke
"""

from __future__ import annotations

import argparse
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
from mmarl_custom.customized_envs.mapdn_baseline.entrypoint import RenderEntrypoint
from mmarl_custom.customized_envs.mapdn_baseline.exp_config import MapdnBaselineConfig

# ─── 复用 MAPDN 框架的扰动配置（不重新实现）───
from mapdn.environments.var_voltage_control.disturbances.DisturbanceConfig import (
    DisturbanceConfig,
    DisturbanceType,
)
from mapdn.environments.var_voltage_control.disturbances.DisturbanceFactory import (
    DisturbanceFactory,
)


# ════════════════════════════════════════════════════════════════════════════════
# CLI 解析
# ════════════════════════════════════════════════════════════════════════════════


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MAPDN 可视化诊断：导出每步每节点 CSV")
    parser.add_argument(
        "--scenario",
        choices=["case33_3min_final", "case141_3min_final", "case322_3min_final"],
        default="case33_3min_final",
        help="MAPDN 电网场景",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="checkpoint 路径，可指向 models/、train/ 或 train/models/",
    )
    parser.add_argument(
        "--from-experiment",
        type=str,
        default=None,
        help="从 sources/new_arch/runs/*/{exp_name} 自动解析最新 checkpoint",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="渲染 episode 数（每 episode = max_cycles 步）",
    )
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        help="覆盖 episode 步数（默认 240）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="随机种子",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/mapdn_diag",
        help="输出目录的父目录（实际目录 = {output-dir}/{时间戳}-{name}）",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="自定义运行名（默认从 scenario+checkpoint 推断）",
    )
    parser.add_argument(
        "--no-lines",
        action="store_true",
        help="跳过 line_metrics.csv（线路负载率）",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help=(
            "MAPDN 电网数据目录（包含 case33_3min_final/ 等子目录）。"
            "默认使用 env_cfg 中的相对路径；本仓库未携带数据时必须显式传入。"
        ),
    )
    # ─── 扰动相关（复用框架现有 DisturbanceConfig，详见 disturbances/ ）───
    parser.add_argument(
        "--disturbance",
        choices=["none", "load_change", "pv_boost"],
        default="none",
        help="扰动类型；none 表示无扰动（与默认行为一致）",
    )
    parser.add_argument(
        "--disturbance-multiplier",
        type=float,
        default=2.0,
        help=(
            "扰动倍率（每步生效）。"
            "load_change: load.q_mvar *= multiplier；"
            "pv_boost: sgen.p_mw *= multiplier（自动 clip 到 s_max）"
        ),
    )
    parser.add_argument(
        "--disturbance-start",
        type=int,
        default=60,
        help="扰动起始 step（含）",
    )
    parser.add_argument(
        "--disturbance-end",
        type=int,
        default=10**9,
        help="扰动结束 step（不含），默认整 episode 持续",
    )
    return parser.parse_args()


# ════════════════════════════════════════════════════════════════════════════════
# 扰动构造（脚本层封装；复用框架的 DisturbanceConfig）
# ════════════════════════════════════════════════════════════════════════════════


def build_disturbance_configs(args: argparse.Namespace) -> list[DisturbanceConfig]:
    """根据 CLI 参数构造扰动配置列表。

    当前支持：
      - load_change：每步把 load.q_mvar 乘以 multiplier
      - pv_boost：每步把 sgen.p_mw 乘以 multiplier（自动 clip 到 s_max）
    返回空列表 ⇒ 与原行为完全一致（无扰动）。
    """
    if args.disturbance == "none":
        return []
    if args.disturbance == "load_change":
        return [
            DisturbanceConfig(
                type=DisturbanceType.load_change.value,  # factory 用字符串作 key
                start_at=args.disturbance_start,
                end_at=args.disturbance_end,
                disturbance_args={"multiplier": args.disturbance_multiplier},
                is_random=False,
            )
        ]
    if args.disturbance == "pv_boost":
        return [
            DisturbanceConfig(
                type=DisturbanceType.pv_boost.value,
                start_at=args.disturbance_start,
                end_at=args.disturbance_end,
                disturbance_args={"multiplier": args.disturbance_multiplier},
                is_random=False,
            )
        ]
    raise ValueError(f"未知扰动类型: {args.disturbance}")


# ════════════════════════════════════════════════════════════════════════════════
# Checkpoint 路径解析（直接借鉴 sumo 脚本）
# ════════════════════════════════════════════════════════════════════════════════


def normalize_checkpoint_path(path_str: str) -> Path:
    """归一化 checkpoint 路径：支持 models/ / train/ / train/models/ 三种入口。"""
    path = Path(path_str).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"checkpoint 不存在: {path}")

    if path.is_file():
        return path.resolve()

    # 优先选含 .pt 的目录（HARL restore 直接从该目录读 actor_agent*.pt）
    candidates = [path / "models", path / "train" / "models", path]
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            if any(candidate.glob("*.pt")):
                return candidate.resolve()

    raise FileNotFoundError(f"在 {path} 及其 models/ 子目录下都找不到 *.pt 文件")


def find_experiment_dir(experiment_name: str) -> Path:
    """从 sources/new_arch/runs/*/{exp_name} 查找最新的实验目录。"""
    candidates = sorted(Path("sources/new_arch/runs").glob(f"*/{experiment_name}"))
    if not candidates:
        raise FileNotFoundError(
            f"未找到实验目录: {experiment_name}（搜索路径: sources/new_arch/runs/*/{experiment_name}）"
        )
    return max(candidates, key=lambda candidate: candidate.stat().st_mtime)


def resolve_checkpoint(args: argparse.Namespace) -> tuple[Path, str]:
    """从 CLI 参数解析 checkpoint 路径，返回 (路径, 来源标签)。"""
    if args.checkpoint:
        return normalize_checkpoint_path(args.checkpoint), "checkpoint.path"

    if args.from_experiment:
        exp_dir = find_experiment_dir(args.from_experiment)
        ckpt_cfg = CheckpointConfig(from_experiment=args.from_experiment)
        return normalize_checkpoint_path(str(ckpt_cfg.resolve_path(exp_dir))), "checkpoint.from_experiment"

    raise ValueError("必须提供 --checkpoint 或 --from-experiment")


# ════════════════════════════════════════════════════════════════════════════════
# 输出目录命名
# ════════════════════════════════════════════════════════════════════════════════


def build_output_name(args: argparse.Namespace) -> str:
    if args.run_name:
        return args.run_name
    if args.from_experiment:
        return f"{args.scenario}_{args.from_experiment}"
    if args.checkpoint:
        ckpt_tag = Path(args.checkpoint).expanduser().resolve().parent.name
        return f"{args.scenario}_{ckpt_tag}"
    return args.scenario


def build_output_dir(args: argparse.Namespace) -> Path:
    timestamp = datetime.now().strftime("%y%m%d-%H%M%S")
    return Path(args.output_dir) / f"{timestamp}-{build_output_name(args)}"


def _inject_disturbances(runner: Any, configs: list[DisturbanceConfig]) -> None:
    """把 DisturbanceFactory 实例直接挂到底层 VoltageControl 上。

    框架链路上 mapdn_interface.py 把 disturbances=[] 写死了，诊断脚本不动框架，
    用与 _disable_pyglet_render 同款的"runner 构建后注入"hook，复用框架的
    DisturbanceConfig + DisturbanceFactory，不重新实现扰动逻辑。

    注入位置在 root_env (VoltageControl)，因为：
      - VoltageControl.step() 在每步末尾遍历 self.disturbances 调 execute_with_frame
      - VoltageControl.reset() 也会调 disturbance.reset()，注入后 reset 链路正常
    """
    if not configs:
        return
    envs = getattr(runner, "envs", None)
    if envs is None:
        return
    inner_envs = getattr(envs, "envs", None) or [envs]
    for inner in inner_envs:
        root = getattr(inner, "root_env", None)
        if root is None:
            continue
        for cfg in configs:
            root.disturbances.append(DisturbanceFactory(cfg, root))


def _disable_pyglet_render(runner: Any) -> None:
    """无头环境绕过 MAPDN pyglet GUI：把链路上每一层 render() 替换为 no-op。

    HARL render 循环会强制 envs.render() 抓 rgb 帧；MAPDN 的 render() 走 pyglet/X11，
    无头服务器没有 DISPLAY 会崩。我们的 collector 只关心 step 数据，不需要 rgb 帧。
    """
    envs = getattr(runner, "envs", None)
    if envs is None:
        return

    def _noop_render(*_args: Any, **_kwargs: Any) -> None:
        return None

    inner_envs = getattr(envs, "envs", None) or [envs]
    for inner in inner_envs:
        # interface_env 层
        if hasattr(inner, "render"):
            try:
                inner.render = _noop_render  # type: ignore[method-assign]
            except (AttributeError, TypeError):
                pass
        # library_env 层
        lib = getattr(inner, "library_env", None)
        if lib is not None and hasattr(lib, "render"):
            try:
                lib.render = _noop_render  # type: ignore[method-assign]
            except (AttributeError, TypeError):
                pass
        # root_env 层（VoltageControl）
        root = getattr(inner, "root_env", None)
        if root is not None and hasattr(root, "render"):
            try:
                root.render = _noop_render  # type: ignore[method-assign]
            except (AttributeError, TypeError):
                pass


# ════════════════════════════════════════════════════════════════════════════════
# Episode summary 构建
# ════════════════════════════════════════════════════════════════════════════════


def build_summary(
    step_df: pd.DataFrame,
    sgen_df: pd.DataFrame,
    bus_df: pd.DataFrame,
    *,
    checkpoint_path: str,
    checkpoint_source: str,
    scenario: str,
) -> pd.DataFrame:
    """从全量 step/sgen/bus rows 提炼 episode 级时间线汇总。

    每个 episode 一行；如果 episodes=1 则只有一行。
    """
    if step_df.empty:
        return pd.DataFrame([{
            "checkpoint_path": checkpoint_path,
            "checkpoint_source": checkpoint_source,
            "scenario": scenario,
        }])

    rows: list[dict[str, Any]] = []
    for episode_idx, ep_step in step_df.groupby("episode_idx"):
        ep_sgen = sgen_df[sgen_df["episode_idx"] == episode_idx]
        ep_bus = bus_df[bus_df["episode_idx"] == episode_idx]

        # 时间线：第一次进入 transient / collapse 的 step
        transient_rows = ep_step[ep_step["transient_phase_code"] == 1]
        collapse_rows = ep_step[ep_step["transient_phase_code"] == 2]
        violation_rows = ep_step[ep_step["n_violation"] > 0]

        first_violation = float(violation_rows.iloc[0]["step"]) if not violation_rows.empty else None
        first_transient = float(transient_rows.iloc[0]["step"]) if not transient_rows.empty else None
        first_collapse = float(collapse_rows.iloc[0]["step"]) if not collapse_rows.empty else None

        lead_time = None
        if first_transient is not None and first_collapse is not None:
            lead_time = first_collapse - first_transient

        # q 余量耗尽：哪个 sgen 最先打到 90%
        if not ep_sgen.empty:
            q_saturated = ep_sgen[ep_sgen["q_utilization_pct"] > 90.0]
            first_q_saturated_step = float(q_saturated.iloc[0]["step"]) if not q_saturated.empty else None
            first_q_saturated_sgen = int(q_saturated.iloc[0]["sgen_idx"]) if not q_saturated.empty else None
            max_q_util = float(ep_sgen["q_utilization_pct"].max())
        else:
            first_q_saturated_step = None
            first_q_saturated_sgen = None
            max_q_util = None

        # 最严重越限的 bus
        if not ep_bus.empty:
            worst_bus_row = ep_bus.loc[ep_bus["violation_severity"].idxmax()]
            worst_bus_id = int(worst_bus_row["bus_idx"])
            worst_bus_step = float(worst_bus_row["step"])
            worst_severity = float(worst_bus_row["violation_severity"])
        else:
            worst_bus_id = None
            worst_bus_step = None
            worst_severity = None

        rows.append({
            "checkpoint_path": checkpoint_path,
            "checkpoint_source": checkpoint_source,
            "scenario": scenario,
            "episode_idx": int(episode_idx),
            "total_steps": int(len(ep_step)),
            "total_reward": float(ep_step["reward"].sum()),
            "max_violation_count": int(ep_step["n_violation"].max()),
            "max_violation_ratio": float(ep_step["violation_ratio"].max()),
            "mean_violation_ratio": float(ep_step["violation_ratio"].mean()),
            "first_violation_step": first_violation,
            "first_transient_step": first_transient,
            "first_collapse_step": first_collapse,
            "lead_time_transient_to_collapse": lead_time,
            "max_q_utilization_pct": max_q_util,
            "first_q_saturated_step": first_q_saturated_step,
            "first_q_saturated_sgen": first_q_saturated_sgen,
            "worst_bus_id": worst_bus_id,
            "worst_bus_step": worst_bus_step,
            "worst_violation_severity": worst_severity,
            "min_vm_pu_overall": float(ep_step["min_vm_pu"].min()),
            "max_vm_pu_overall": float(ep_step["max_vm_pu"].max()),
        })

    return pd.DataFrame(rows)


# ════════════════════════════════════════════════════════════════════════════════
# 主流程
# ════════════════════════════════════════════════════════════════════════════════


def run(args: argparse.Namespace) -> None:
    output_dir = build_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ─── 1. 解析 checkpoint ───
    checkpoint_path, checkpoint_source = resolve_checkpoint(args)
    print(f"✓ checkpoint: {checkpoint_path}  ({checkpoint_source})")

    # ─── 2. 构造配置（render 模式）───
    cfg = MapdnBaselineConfig()
    cfg.mode = RunMode.RENDER
    cfg.wandb.enabled = False  # 诊断模式不上报
    cfg.env_cfg.scenario = args.scenario
    if args.max_cycles is not None:
        cfg.env_cfg.max_cycles = args.max_cycles
    if args.data_path is not None:
        cfg.env_cfg.data_path = args.data_path
    cfg.env_cfg.__post_init__()  # 重新触发 action_scale/action_bias + data_path 末尾 / 处理

    cfg.eval_algo_cfg.seed.seed = args.seed
    cfg.eval_algo_cfg.render.use_render = True
    cfg.eval_algo_cfg.render.render_episodes = args.episodes
    cfg.eval_algo_cfg.render.n_render_threads = 1  # 串行，方便采集

    # ─── 3. 转 ExperimentConfig + checkpoint ───
    experiment = cfg.to_experiment()
    checkpoint_cfg = CheckpointConfig(path=str(checkpoint_path))

    # ─── 4. 创建 RenderEntrypoint，手动构造 runner，注入 collector ───
    entrypoint = RenderEntrypoint(experiment=experiment, checkpoint=checkpoint_cfg)
    entrypoint._new_arch_results_dir = output_dir

    run_name = args.run_name or build_output_name(args)
    entrypoint._build_runner_with_checkpoint(
        mode="render",
        exp_name=run_name,
        checkpoint_path=str(checkpoint_path),
    )

    if entrypoint._runner is None:
        raise RuntimeError("runner 初始化失败")

    collector = MapdnDiagnosticsCollector(
        MapdnDiagnosticsConfig(record_lines=not args.no_lines)
    )
    entrypoint._runner.set_render_collector(collector)

    # 禁用 MAPDN 的 pyglet GUI render（无头服务器无 X11；CSV 采集不需要 rgb 帧）
    _disable_pyglet_render(entrypoint._runner)

    # 注入扰动（与 _disable_pyglet_render 同款 hook 风格，runner 构建后再写入）
    disturbance_configs = build_disturbance_configs(args)
    if disturbance_configs:
        print(
            f"✓ 注入扰动：{args.disturbance} "
            f"multiplier={args.disturbance_multiplier} "
            f"[step {args.disturbance_start}, {args.disturbance_end})"
        )
    _inject_disturbances(entrypoint._runner, disturbance_configs)

    # ─── 5. 执行 render ───
    print(f"✓ 开始 render：{args.episodes} episodes × {cfg.env_cfg.max_cycles} steps")
    entrypoint._runner.render("rgb_array")

    if entrypoint._runner is not None:
        try:
            if hasattr(entrypoint._runner, "eval_envs") and entrypoint._runner.eval_envs is not None:
                entrypoint._runner.eval_envs.close()
        finally:
            entrypoint._runner.close()

    # ─── 6. 落盘 5 张 CSV ───
    results = collector.get_results()
    sgen_df = pd.DataFrame(results["sgen_rows"])
    bus_df = pd.DataFrame(results["bus_rows"])
    line_df = pd.DataFrame(results["line_rows"])
    step_df = pd.DataFrame(results["step_rows"])

    paths = {
        "sgen_metrics.csv": sgen_df,
        "bus_metrics.csv": bus_df,
        "line_metrics.csv": line_df,
        "metrics.csv": step_df,
    }
    for fname, df in paths.items():
        out = output_dir / fname
        df.to_csv(out, index=False)
        print(f"  ✓ {fname}: {len(df)} 行  →  {out}")

    summary_df = build_summary(
        step_df,
        sgen_df,
        bus_df,
        checkpoint_path=str(checkpoint_path),
        checkpoint_source=checkpoint_source,
        scenario=args.scenario,
    )
    summary_path = output_dir / "summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"  ✓ summary.csv: {len(summary_df)} 行  →  {summary_path}")

    print(f"\n✓ 完成。输出目录: {output_dir}")


def main() -> None:
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
