"""
Collapse 早期预警信号分析

读取 sumo_visual_diagnostics 跑出来的 run 目录（含 metrics.csv + node_metrics.csv），
找出每个候选信号在真正 collapse 之前出现"明确拐点"的提前步数（lead time）。

两种模式:
    --run-dir <one>           单 run 详细分析：写入 <run>/signals/
    --compare <r1> <r2> ...   多 run 按 collapse 起点对齐叠图：写入 outputs/signal_analysis/compare_<ts>/

候选信号（9 个）:
    全局（来自 metrics.csv）:
        system_total_running, queued_vehicles, system_mean_speed,
        system_total_waiting_time, network_t_max, bottleneck_queue
    节点级聚合（来自 node_metrics.csv，每 step 全网络取 max）:
        max_lane_queue_ratio_max, pressure_abs_max, max_lane_density_max

每个信号自动用 Savitzky-Golay (window=7, polyorder=2) 同时给出 平滑值 / 一阶导 / 二阶导，
拐点定义为：在 [collapse_step - 30, collapse_step - 5] 这个 baseline 窗口上算二阶导的 σ，
首次超过 sigma_mult * σ 的步即拐点。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # ── 服务器无显示，必须用非交互后端 ──
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


# ════════════════════════════════════════════════════════════════
# 信号配置
# ════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class SignalSpec:
    """单个候选信号的元信息"""

    column: str           # 在合并后 DataFrame 中的列名
    title: str            # 中文显示名
    source: str           # 'global' or 'node_max' / 'node_abs_max'


SIGNAL_SPECS: tuple[SignalSpec, ...] = (
    # ── Global signals (from metrics.csv) ────────────────────
    SignalSpec("system_total_running",       "Total running vehicles",       "global"),
    SignalSpec("queued_vehicles",            "Queued vehicles",              "global"),
    SignalSpec("system_mean_speed",          "Mean speed (m/s)",             "global"),
    SignalSpec("system_total_waiting_time",  "Total waiting time",           "global"),
    SignalSpec("network_t_max",              "Network max waiting time",     "global"),
    SignalSpec("bottleneck_queue",           "Bottleneck queue",             "global"),
    # ── Node-aggregated signals (from node_metrics.csv) ──────
    SignalSpec("max_lane_queue_ratio_max",   "Max lane queue ratio (net)",   "node_max"),
    SignalSpec("pressure_abs_max",           "Node pressure |.| (net max)",  "node_abs_max"),
    SignalSpec("max_lane_density_max",       "Max lane density (net)",       "node_max"),
)


# ════════════════════════════════════════════════════════════════
# 节点级信号配置（--node-id 模式专用）
# ════════════════════════════════════════════════════════════════
NODE_SIGNAL_SPECS: tuple[SignalSpec, ...] = (
    SignalSpec("queued_vehicles",            "Queued vehicles (node)",        "node"),
    SignalSpec("max_lane_queue_ratio",       "Max lane queue ratio (node)",   "node"),
    SignalSpec("mean_lane_queue_ratio",      "Mean lane queue ratio (node)",  "node"),
    SignalSpec("max_lane_density",           "Max lane density (node)",       "node"),
    SignalSpec("accumulated_waiting_time",   "Accumulated waiting (node)",    "node"),
    SignalSpec("average_speed",              "Average speed (node, m/s)",     "node"),
    SignalSpec("pressure",                   "Pressure (node)",               "node"),
    SignalSpec("delta_queued_vehicles",      "delta queue (node)",            "node"),
)


# ════════════════════════════════════════════════════════════════
# I/O
# ════════════════════════════════════════════════════════════════
def load_signals(run_dir: Path) -> pd.DataFrame:
    """
    把全局 metrics.csv 和节点 node_metrics.csv 合并成一个按 control_step 索引的 DataFrame。

    节点级信号按 control_step 在全网络聚合：
        - max_lane_queue_ratio_max  = max(node 上的 max_lane_queue_ratio)
        - max_lane_density_max      = max(node 上的 max_lane_density)
        - pressure_abs_max          = max(|node 上的 pressure|)
    """
    metrics_csv = run_dir / "metrics.csv"
    node_csv = run_dir / "node_metrics.csv"
    if not metrics_csv.exists():
        raise FileNotFoundError(f"找不到 {metrics_csv}")
    if not node_csv.exists():
        raise FileNotFoundError(f"找不到 {node_csv}")

    df_global = pd.read_csv(metrics_csv)
    df_node = pd.read_csv(node_csv)

    # 节点级聚合：每 control_step 一行
    grouped = df_node.groupby("control_step", as_index=False).agg(
        max_lane_queue_ratio_max=("max_lane_queue_ratio", "max"),
        max_lane_density_max=("max_lane_density", "max"),
        pressure_abs_max=("pressure", lambda s: float(np.max(np.abs(s)))),
    )

    merged = df_global.merge(grouped, on="control_step", how="left")
    return merged


# ════════════════════════════════════════════════════════════════
# Collapse 起点检测
# ════════════════════════════════════════════════════════════════
def find_collapse_step(
    df: pd.DataFrame,
    mode: str = "phase",
    speed_threshold: float = 0.5,
    persist_steps: int = 5,
) -> int | None:
    """
    找到 collapse 起点的 control_step。

    :param df: 合并后的信号 DataFrame
    :param mode:
        'phase'    - 用 transient_phase 首次切到 'collapse'
        'speed'    - system_mean_speed 连续 persist_steps 步 < speed_threshold
    """
    if mode == "phase":
        if "transient_phase" not in df.columns:
            return None
        mask = df["transient_phase"] == "collapse"
        if not mask.any():
            return None
        return int(df.loc[mask, "control_step"].iloc[0])

    if mode == "speed":
        speeds = df["system_mean_speed"].to_numpy(dtype=float)
        steps = df["control_step"].to_numpy(dtype=int)
        below = speeds < speed_threshold
        # 找首次连续 persist_steps 步都 below 的位置
        run_start = -1
        for i, b in enumerate(below):
            if b:
                if run_start < 0:
                    run_start = i
                if i - run_start + 1 >= persist_steps:
                    return int(steps[run_start])
            else:
                run_start = -1
        return None

    raise ValueError(f"unknown mode: {mode}")


def find_node_collapse_step(
    node_df: pd.DataFrame,
    queue_thresh: float = 15.0,
    ratio_thresh: float = 0.7,
    persist_steps: int = 5,
    smooth_window: int = 11,
) -> int | None:
    """
    节点级 collapse 起点检测——为什么不沿用 transient_phase 标签:

    全局/节点级 detector 在 episode 末段路网清空时会"假 collapse"
    （speed=0 但其实是没车），这把真正的"局部持续高负载段"淹没了。
    所以这里直接用物理量判定:

    "queue 持续超 Q_thresh" OR "lane_ratio 持续超 R_thresh"，二选一最早者。

    *关键*: 节点级 queue 受红绿灯切换影响，原始值在 0~peak 之间反复抖动，
    "原始值持续 N 步超阈值"几乎不可能满足。这里先用 SG 平滑（窗口 11，
    覆盖一个红绿灯周期）抹掉切换瞬时低谷，再判 "平滑后持续 N 步超阈值"。

    :param node_df: 单节点的逐 step DataFrame，按 control_step 升序
    :param queue_thresh: queue 阈值（针对平滑后的 queue）
    :param ratio_thresh: max_lane_queue_ratio 阈值（针对平滑后的）
    :param persist_steps: 连续多少步保持超阈值
    :param smooth_window: SG 平滑窗口（应覆盖一个红绿灯切换周期）
    :return: 满足条件的最早 control_step；找不到返回 None
    """
    queue_raw = node_df["queued_vehicles"].to_numpy(dtype=float)
    ratio_raw = node_df["max_lane_queue_ratio"].to_numpy(dtype=float)
    n = len(queue_raw)
    win = min(smooth_window, n if n % 2 == 1 else n - 1)
    if win >= 5:
        queue_s = savgol_filter(queue_raw, window_length=win, polyorder=2)
        ratio_s = savgol_filter(ratio_raw, window_length=win, polyorder=2)
    else:
        queue_s, ratio_s = queue_raw, ratio_raw

    over = (queue_s > queue_thresh) | (ratio_s > ratio_thresh)
    steps = node_df["control_step"].to_numpy(dtype=int)

    run_start = -1
    for i, ok in enumerate(over):
        if ok:
            if run_start < 0:
                run_start = i
            if i - run_start + 1 >= persist_steps:
                return int(steps[run_start])
        else:
            run_start = -1
    return None


def find_node_collapse_intervals(
    node_df: pd.DataFrame,
    queue_thresh: float = 15.0,
    ratio_thresh: float = 0.7,
    persist_steps: int = 5,
    smooth_window: int = 11,
) -> list[tuple[int, int]]:
    """
    返回**所有**"持续高位段"区间 [(start_step, end_step), ...]

    与 find_node_collapse_step 用同一套阈值 + 平滑判定，区别在于:
        - 不止返回第一段，而是把整个 episode 内所有"连续高位"段都列出来
        - 短于 persist_steps 的段被视为噪声丢弃（红绿灯瞬时尖峰）
        - 每段 (start, end) 是闭区间，end = 该段最后一个超阈值的 step
    """
    queue_raw = node_df["queued_vehicles"].to_numpy(dtype=float)
    ratio_raw = node_df["max_lane_queue_ratio"].to_numpy(dtype=float)
    n = len(queue_raw)
    win = min(smooth_window, n if n % 2 == 1 else n - 1)
    if win >= 5:
        queue_s = savgol_filter(queue_raw, window_length=win, polyorder=2)
        ratio_s = savgol_filter(ratio_raw, window_length=win, polyorder=2)
    else:
        queue_s, ratio_s = queue_raw, ratio_raw

    over = (queue_s > queue_thresh) | (ratio_s > ratio_thresh)
    steps = node_df["control_step"].to_numpy(dtype=int)

    intervals: list[tuple[int, int]] = []
    run_start_idx = -1
    for i, ok in enumerate(over):
        if ok and run_start_idx < 0:
            run_start_idx = i
        elif not ok and run_start_idx >= 0:
            length = i - run_start_idx
            if length >= persist_steps:
                intervals.append((int(steps[run_start_idx]), int(steps[i - 1])))
            run_start_idx = -1
    # 收尾：episode 结束时仍处于高位
    if run_start_idx >= 0:
        length = len(over) - run_start_idx
        if length >= persist_steps:
            intervals.append((int(steps[run_start_idx]), int(steps[-1])))
    return intervals


# ════════════════════════════════════════════════════════════════
# 平滑 & 拐点
# ════════════════════════════════════════════════════════════════
def smooth_and_diff(
    series: pd.Series,
    window: int = 7,
    polyorder: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    用 Savitzky-Golay 同时返回平滑值 / 一阶导 / 二阶导。

    样本太少时退化为 (原始, 0, 0)，避免崩溃。
    """
    x = series.to_numpy(dtype=float)
    n = len(x)
    win = min(window, n if n % 2 == 1 else n - 1)
    if win < polyorder + 2:
        return x.copy(), np.zeros_like(x), np.zeros_like(x)
    smoothed = savgol_filter(x, window_length=win, polyorder=polyorder)
    d1 = savgol_filter(x, window_length=win, polyorder=polyorder, deriv=1)
    d2 = savgol_filter(x, window_length=win, polyorder=polyorder, deriv=2)
    return smoothed, d1, d2


def detect_inflection_step(
    steps: np.ndarray,
    d1: np.ndarray,
    baseline_window: tuple[int, int],
    sigma_mult: float = 2.0,
    persist_steps: int = 5,
) -> int | None:
    """
    "持续变化点"检测——找一阶导首次连续 persist_steps 步偏离 baseline mean ± sigma_mult * σ
    的起始 step。

    为什么用一阶导而不是二阶导：
        - 二阶导对单步 spike 极敏感（只要一帧抖动就能超阈值），
          被定为拐点的位置往往是噪声尖峰而不是真正的趋势改变。
        - 一阶导 = 斜率，直接反映"信号是否开始持续上升/下降"，
          配上"连续 N 步保持偏离"的约束，就只在真正的趋势改变处触发。

    :param d1: 一阶导（不是二阶导！）
    :param baseline_window: 稳定段，用来估计 d1 的均值和噪声 σ
    :param sigma_mult: 偏离阈值倍数（默认 2.0）
    :param persist_steps: 连续多少步保持偏离才算拐点（默认 5）
    """
    bs, be = baseline_window
    base_mask = (steps >= bs) & (steps <= be)
    if base_mask.sum() < 3:
        return None
    base_mean = float(np.mean(d1[base_mask]))
    base_std = float(np.std(d1[base_mask])) or 1e-9
    high = base_mean + sigma_mult * base_std
    low = base_mean - sigma_mult * base_std

    # 在 baseline 之后的位置寻找：连续 persist_steps 步偏离阈值的最早起点
    after_mask = steps > be
    over = after_mask & ((d1 > high) | (d1 < low))
    run_start = -1
    for i, ok in enumerate(over):
        if ok:
            if run_start < 0:
                run_start = i
            if i - run_start + 1 >= persist_steps:
                return int(steps[run_start])
        else:
            run_start = -1
    return None


def compute_baseline_window(
    collapse_step: int,
    pre_min: int = 30,
    pre_max: int = 70,
    floor: int = 5,
) -> tuple[int, int]:
    """
    自适应 baseline 窗口：[collapse - pre_max, collapse - pre_min]

    默认 [collapse - 70, collapse - 30]：保证 baseline 落在远早于 collapse 的真正稳定段。
    若 collapse 太靠前导致窗口宽度不足 5 步，则收缩到 [floor, collapse - 5]。
    """
    end = collapse_step - pre_min
    start = collapse_step - pre_max
    if end - start < 5 or start < floor:
        # 退化策略：collapse 很早，没有理想 baseline，尽量找早期一段
        start = floor
        end = max(floor + 5, collapse_step - 5)
    return (start, end)


# ════════════════════════════════════════════════════════════════
# 单 run 分析
# ════════════════════════════════════════════════════════════════
def analyze_single(
    run_dir: Path,
    mode: str,
    speed_threshold: float,
    persist_steps_collapse: int,
    persist_steps: int,
    sigma_mult: float,
    sg_window: int,
    zoom_pre: int,
    zoom_post: int,
) -> None:
    df = load_signals(run_dir)
    collapse_step = find_collapse_step(df, mode, speed_threshold, persist_steps_collapse)
    if collapse_step is None:
        raise RuntimeError(
            f"未在 {run_dir.name} 中检测到 collapse"
            f"（mode={mode}, threshold={speed_threshold}, persist={persist_steps}）"
        )

    baseline = compute_baseline_window(collapse_step)
    print(f"\n=== {run_dir.name} ===")
    print(f"collapse 起点: control_step={collapse_step}")
    print(f"baseline 窗口: step {baseline[0]}–{baseline[1]}")

    # ── 计算每个信号的平滑+导数+拐点 ──────────────────────────
    steps = df["control_step"].to_numpy(dtype=int)
    panels: list[dict] = []
    rows: list[dict] = []
    for spec in SIGNAL_SPECS:
        if spec.column not in df.columns:
            print(f"  [skip] {spec.column} 不存在")
            continue
        raw = df[spec.column].to_numpy(dtype=float)
        smoothed, d1, d2 = smooth_and_diff(df[spec.column], window=sg_window)
        infl = detect_inflection_step(steps, d1, baseline, sigma_mult, persist_steps)
        lead_steps = (collapse_step - infl) if infl is not None else None
        rows.append(
            {
                "signal": spec.column,
                "title": spec.title,
                "inflection_step": infl,
                "collapse_step": collapse_step,
                "lead_time_steps": lead_steps,
                "lead_time_seconds": (lead_steps * 30) if lead_steps is not None else None,
            }
        )
        panels.append(
            dict(spec=spec, raw=raw, smoothed=smoothed, d1=d1, d2=d2, inflection=infl)
        )

    out_dir = run_dir / "signals"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── lead time table ──────────────────────────────────────
    table = pd.DataFrame(rows)
    table_path = out_dir / "lead_time_table.csv"
    table.to_csv(table_path, index=False)
    print(f"\n[输出] {table_path}")
    print(table[["title", "inflection_step", "lead_time_steps", "lead_time_seconds"]]
          .to_string(index=False))

    # ── 全景图 + zoom ────────────────────────────────────────
    full_xlim = (0, int(steps.max()))
    _draw_panel_grid(
        panels, steps, collapse_step, baseline, full_xlim,
        out_dir / "signals_overview.png",
        title=f"{run_dir.name} | collapse @ step {collapse_step} | overview",
    )

    zoom_xlim = (
        max(0, collapse_step - zoom_pre),
        min(int(steps.max()), collapse_step + zoom_post),
    )
    _draw_panel_grid(
        panels, steps, collapse_step, baseline, zoom_xlim,
        out_dir / "signals_zoom.png",
        title=f"{run_dir.name} | collapse @ step {collapse_step} | "
              f"zoom [{zoom_xlim[0]}, {zoom_xlim[1]}]",
    )


def analyze_single_node(
    run_dir: Path,
    node_id: int,
    queue_thresh: float,
    ratio_thresh: float,
    persist_node_collapse: int,
    persist_steps: int,
    sigma_mult: float,
    sg_window: int,
    zoom_pre: int,
    zoom_post: int,
) -> None:
    """
    节点级单 run 分析

    与全局 analyze_single 的区别:
        - 数据源：node_metrics.csv 过滤到指定 node_id
        - collapse 起点：用 queue/lane_ratio 阈值持续判定（不依赖 detector 的 phase 标签）
        - 信号清单：8 个节点级字段
        - 输出目录：signals_node_<id>/
        - 图样式：每段堵车区间用红色色块覆盖，不画 baseline / 拐点 / lead 标尺
    """
    node_csv = run_dir / "node_metrics.csv"
    if not node_csv.exists():
        raise FileNotFoundError(f"找不到 {node_csv}")
    df_all = pd.read_csv(node_csv)
    df = df_all[df_all["ts_id"] == node_id].sort_values("control_step").reset_index(drop=True)
    if df.empty:
        avail = sorted(df_all["ts_id"].unique().tolist())
        raise RuntimeError(f"node_id={node_id} 不存在；可选: {avail}")

    intervals = find_node_collapse_intervals(
        df,
        queue_thresh=queue_thresh,
        ratio_thresh=ratio_thresh,
        persist_steps=persist_node_collapse,
    )
    if not intervals:
        raise RuntimeError(
            f"节点 {node_id} 在该 run 上未达到局部拥堵阈值"
            f"（queue>{queue_thresh} OR lane_ratio>{ratio_thresh}, 持续 {persist_node_collapse} 步）"
        )

    # 第一段起点用作 baseline 锚点和"代表性 collapse_step"（图标题用）
    collapse_step = intervals[0][0]
    baseline = compute_baseline_window(collapse_step)
    print(f"\n=== {run_dir.name} | node {node_id} ===")
    print(f"检测到 {len(intervals)} 段持续局部拥堵:")
    for i, (cs, ce) in enumerate(intervals):
        print(f"  [{i + 1}] step {cs}–{ce} (持续 {ce - cs + 1} 步)")
    print(f"baseline 窗口（基于第一段起点 {collapse_step}）: step {baseline[0]}–{baseline[1]}")

    steps = df["control_step"].to_numpy(dtype=int)
    panels: list[dict] = []
    rows: list[dict] = []
    for spec in NODE_SIGNAL_SPECS:
        if spec.column not in df.columns:
            print(f"  [skip] {spec.column} 不存在于 node_metrics.csv")
            continue
        raw = df[spec.column].to_numpy(dtype=float)
        smoothed, d1, d2 = smooth_and_diff(df[spec.column], window=sg_window)
        infl = detect_inflection_step(steps, d1, baseline, sigma_mult, persist_steps)
        lead_steps = (collapse_step - infl) if infl is not None else None
        rows.append(
            {
                "node_id": node_id,
                "signal": spec.column,
                "title": spec.title,
                "inflection_step": infl,
                "first_collapse_step": collapse_step,
                "lead_time_steps": lead_steps,
                "lead_time_seconds": (lead_steps * 30) if lead_steps is not None else None,
            }
        )
        panels.append(
            dict(spec=spec, raw=raw, smoothed=smoothed, d1=d1, d2=d2, inflection=infl)
        )

    out_dir = run_dir / f"signals_node_{node_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 把多段拥堵区间也存一份 CSV（便于事后程序化分析）
    intervals_df = pd.DataFrame(
        [{"start_step": cs, "end_step": ce, "duration_steps": ce - cs + 1}
         for cs, ce in intervals]
    )
    intervals_path = out_dir / "collapse_intervals.csv"
    intervals_df.to_csv(intervals_path, index=False)
    print(f"\n[输出] {intervals_path}")

    table = pd.DataFrame(rows)
    table_path = out_dir / "lead_time_table.csv"
    table.to_csv(table_path, index=False)
    print(f"[输出] {table_path}")
    print(table[["title", "inflection_step", "lead_time_steps", "lead_time_seconds"]]
          .to_string(index=False))

    # 节点级图共用配置：红色色块标多段拥堵、关 baseline / 拐点 / 导数列
    node_panel_kwargs = dict(
        value_only=True,
        show_baseline=False,
        show_inflection=False,
        collapse_intervals=intervals,
    )

    full_xlim = (0, int(steps.max()))
    _draw_panel_grid(
        panels, steps, collapse_step, baseline, full_xlim,
        out_dir / "signals_overview.png",
        title=f"{run_dir.name} | node {node_id} | "
              f"{len(intervals)} congestion intervals | overview",
        **node_panel_kwargs,
    )

    # zoom 默认窗口拉宽到 collapse 前 100 + 后 250，
    # 覆盖反复"鼓包"的全段，而不是只看第一个鼓包
    node_zoom_pre = max(zoom_pre, 100)
    node_zoom_post = max(zoom_post, 250)
    zoom_xlim = (
        max(0, collapse_step - node_zoom_pre),
        min(int(steps.max()), collapse_step + node_zoom_post),
    )
    _draw_panel_grid(
        panels, steps, collapse_step, baseline, zoom_xlim,
        out_dir / "signals_zoom.png",
        title=f"{run_dir.name} | node {node_id} | first collapse @ {collapse_step} | "
              f"zoom [{zoom_xlim[0]}, {zoom_xlim[1]}]",
        **node_panel_kwargs,
    )


def _draw_panel_grid(
    panels: list[dict],
    steps: np.ndarray,
    collapse_step: int,
    baseline: tuple[int, int],
    xlim: tuple[int, int],
    save_path: Path,
    title: str,
    rescale_y_to_xlim: bool = True,
    value_only: bool = False,
    show_baseline: bool = True,
    show_inflection: bool = True,
    collapse_intervals: list[tuple[int, int]] | None = None,
) -> None:
    """
    :param rescale_y_to_xlim: True 时每个 panel 的 y 轴只按 xlim 内的数据决定，
        避免 collapse 之后的爆炸值（如 waiting_time 飙到千万级）把 baseline 段
        压扁成一条贴底的直线。zoom 图必开，全景图也建议开。
    :param value_only: True 时只画左列（值），不画右列（一阶/二阶导）。
        节点级分析下导数受红绿灯周期污染，参考价值低，默认开启。
    :param show_baseline: 是否画绿色 baseline 背景区（节点级关闭）
    :param show_inflection: 是否画橙色拐点线（节点级关闭）
    :param collapse_intervals: 多段堵车区间 [(start, end), ...]；
        传了之后用红色半透明色块覆盖每段，替代单条红色 collapse 竖线
    """
    n = len(panels)
    n_cols = 1 if value_only else 2
    fig_w = 9 if value_only else 14   # 单列图更宽，给信号更多横向空间
    fig, axes = plt.subplots(n, n_cols, figsize=(fig_w, 2.4 * n), squeeze=False)
    in_xlim = (steps >= xlim[0]) & (steps <= xlim[1])

    for i, p in enumerate(panels):
        spec: SignalSpec = p["spec"]
        ax_v = axes[i, 0]
        ax_d = None if value_only else axes[i, 1]

        # ── Left panel: raw + smoothed ────────────────────
        ax_v.plot(steps, p["raw"], color="0.7", lw=0.7, label="raw")
        ax_v.plot(steps, p["smoothed"], color="C0", lw=1.6, label="smoothed")
        ax_v.set_ylabel(spec.title, fontsize=9)
        ax_v.set_xlim(xlim)

        # 局部 y 范围：只看 xlim 窗口内的数据，避免长尾爆炸压扁前段
        if rescale_y_to_xlim and in_xlim.any():
            local = p["raw"][in_xlim]
            local_smoothed = p["smoothed"][in_xlim]
            lo = float(min(local.min(), local_smoothed.min()))
            hi = float(max(local.max(), local_smoothed.max()))
            pad = (hi - lo) * 0.08 if hi > lo else 1.0
            ax_v.set_ylim(lo - pad, hi + pad)
        if show_baseline:
            ax_v.axvspan(*baseline, color="green", alpha=0.08)
        if collapse_intervals is not None:
            # 多段堵车区间 → 红色半透明色块（节点级模式专用）
            for cs, ce in collapse_intervals:
                ax_v.axvspan(cs, ce, color="red", alpha=0.18)
        else:
            ax_v.axvline(collapse_step, color="red", lw=1.5, alpha=0.85)
        if show_inflection and p["inflection"] is not None and xlim[0] <= p["inflection"] <= xlim[1]:
            ax_v.axvline(p["inflection"], color="orange", lw=1.4, alpha=0.9)
        ax_v.tick_params(labelsize=8)

        # ── 右 panel: 一阶导 + 二阶导（value_only 时跳过）──
        if ax_d is not None:
            ax_d.plot(steps, p["d1"], color="C2", lw=1.0)
            ax_d.set_ylabel("d/dt", color="C2", fontsize=8)
            ax_d2 = ax_d.twinx()
            ax_d2.plot(steps, p["d2"], color="C3", lw=1.0)
            ax_d2.set_ylabel("d^2/dt^2", color="C3", fontsize=8)
            ax_d.set_xlim(xlim)

            if rescale_y_to_xlim and in_xlim.any():
                d1_local = p["d1"][in_xlim]
                d2_local = p["d2"][in_xlim]
                for ax_obj, arr in ((ax_d, d1_local), (ax_d2, d2_local)):
                    lo, hi = float(arr.min()), float(arr.max())
                    pad = (hi - lo) * 0.08 if hi > lo else 1.0
                    ax_obj.set_ylim(lo - pad, hi + pad)
            ax_d.axhline(0, color="0.6", lw=0.4)
            if show_baseline:
                ax_d.axvspan(*baseline, color="green", alpha=0.08)
            if collapse_intervals is not None:
                for cs, ce in collapse_intervals:
                    ax_d.axvspan(cs, ce, color="red", alpha=0.18)
            else:
                ax_d.axvline(collapse_step, color="red", lw=1.5, alpha=0.85)
            if show_inflection and p["inflection"] is not None and xlim[0] <= p["inflection"] <= xlim[1]:
                ax_d.axvline(p["inflection"], color="orange", lw=1.4, alpha=0.9)
            ax_d.tick_params(labelsize=8)
            ax_d2.tick_params(labelsize=8)

        if i == 0:
            # 标题根据开关动态生成
            value_legend_parts = []
            if show_baseline:
                value_legend_parts.append("green=baseline")
            if collapse_intervals is not None:
                value_legend_parts.append("red=collapse intervals")
            else:
                value_legend_parts.append("red=collapse")
            if show_inflection:
                value_legend_parts.append("orange=inflection")
            ax_v.set_title("Value (" + ", ".join(value_legend_parts) + ")", fontsize=9)
            if ax_d is not None:
                ax_d.set_title("d/dt (green) and d^2/dt^2 (red)", fontsize=9)

    axes[-1, 0].set_xlabel("control_step", fontsize=9)
    if not value_only:
        axes[-1, 1].set_xlabel("control_step", fontsize=9)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    print(f"[输出] {save_path}")


# ════════════════════════════════════════════════════════════════
# 多 run 对齐叠图
# ════════════════════════════════════════════════════════════════
def analyze_compare(
    run_dirs: list[Path],
    out_root: Path,
    mode: str,
    speed_threshold: float,
    persist_steps: int,
    align_pre: int,
    align_post: int,
    sg_window: int,
) -> None:
    """
    多 run 比较：把每个 run 的信号按 collapse 起点对齐（x 轴 = step - collapse_step）后叠加。
    每个信号一张图，3 列布局（信号 / 一阶导 / 二阶导）。
    """
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"\n[compare 模式] 输出目录: {out_root}")

    # ── 收集每个 run 的对齐数据 ──────────────────────────────
    runs_data: list[dict] = []
    for rd in run_dirs:
        df = load_signals(rd)
        collapse = find_collapse_step(df, mode, speed_threshold, persist_steps)
        if collapse is None:
            print(f"  [skip] {rd.name} 未检测到 collapse")
            continue
        runs_data.append(dict(name=rd.name, df=df, collapse=collapse))
        print(f"  - {rd.name}: collapse @ {collapse}")

    if len(runs_data) < 2:
        raise RuntimeError(f"compare 模式至少需要 2 个有效 run，目前 {len(runs_data)} 个")

    # ── 每个信号一张图 ──────────────────────────────────────
    for spec in SIGNAL_SPECS:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4))
        axes[0].set_title(f"{spec.title} (value)", fontsize=10)
        axes[1].set_title("d/dt", fontsize=10)
        axes[2].set_title("d^2/dt^2", fontsize=10)
        any_data = False

        for idx, run in enumerate(runs_data):
            df = run["df"]
            if spec.column not in df.columns:
                continue
            steps = df["control_step"].to_numpy(dtype=int)
            collapse = run["collapse"]
            rel = steps - collapse  # 对齐后的 x 轴
            mask = (rel >= -align_pre) & (rel <= align_post)
            if not mask.any():
                continue

            smoothed, d1, d2 = smooth_and_diff(df[spec.column], window=sg_window)
            color = f"C{idx % 10}"
            label = f"{run['name']} (collapse@{collapse})"
            axes[0].plot(rel[mask], smoothed[mask], color=color, lw=1.4, label=label)
            axes[1].plot(rel[mask], d1[mask], color=color, lw=1.0)
            axes[2].plot(rel[mask], d2[mask], color=color, lw=1.0)
            any_data = True

        if not any_data:
            plt.close(fig)
            continue

        for ax in axes:
            ax.axvline(0, color="red", lw=1.2, alpha=0.7)  # collapse 对齐点
            ax.axvline(-30, color="red", ls=":", lw=0.7, alpha=0.5)
            ax.axvline(-50, color="red", ls=":", lw=0.7, alpha=0.5)
            ax.axvline(-80, color="red", ls=":", lw=0.7, alpha=0.5)
            ax.axhline(0, color="0.6", lw=0.4)
            ax.set_xlabel("step - collapse_step", fontsize=9)
            ax.tick_params(labelsize=8)
            ax.grid(alpha=0.2)
        axes[0].legend(fontsize=7, loc="best")

        fig.suptitle(f"{spec.column} | aligned by collapse (x=0 is each run's collapse step)",
                     fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        save_path = out_root / f"{spec.column}.png"
        fig.savefig(save_path, dpi=120)
        plt.close(fig)
        print(f"  [输出] {save_path}")


# ════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collapse 早期预警信号分析")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-dir", type=Path,
                   help="单 run 模式：一个 sumo_visual_diagnostics run 目录")
    g.add_argument("--compare", type=Path, nargs="+",
                   help="多 run 模式：N 个 run 目录，按 collapse 起点对齐叠图")

    p.add_argument("--mode", choices=["phase", "speed"], default="phase",
                   help="collapse 检测方式：phase=用 transient_phase 标签；"
                        "speed=用 system_mean_speed < threshold 持续 N 步")
    p.add_argument("--speed-threshold", type=float, default=0.5,
                   help="speed 模式的速度阈值（默认 0.5 m/s）")
    p.add_argument("--persist-steps", type=int, default=5,
                   help="speed 模式需要连续多少步低于阈值才算 collapse（默认 5）")

    p.add_argument("--sigma-mult", type=float, default=2.0,
                   help="拐点检测：一阶导偏离 baseline 的 σ 倍数阈值，默认 2.0")
    p.add_argument("--inflection-persist", type=int, default=5,
                   help="拐点检测：连续多少步保持偏离才算拐点（避免单步 spike 误判），默认 5")
    p.add_argument("--sg-window", type=int, default=7,
                   help="Savitzky-Golay 窗口长度，必须为奇数，默认 7")

    p.add_argument("--zoom-pre", type=int, default=50,
                   help="单 run zoom 视图：collapse 前多少步，默认 50")
    p.add_argument("--zoom-post", type=int, default=30,
                   help="单 run zoom 视图：collapse 后多少步，默认 30")

    p.add_argument("--align-pre", type=int, default=100,
                   help="compare 模式：对齐后保留 collapse 前多少步，默认 100")
    p.add_argument("--align-post", type=int, default=50,
                   help="compare 模式：对齐后保留 collapse 后多少步，默认 50")
    p.add_argument("--compare-output", type=Path, default=None,
                   help="compare 模式输出目录，默认 outputs/signal_analysis/compare_<ts>")

    # ── 节点级分析（与 --run-dir 配合）──────────────────────
    p.add_argument("--node-id", type=int, default=None,
                   help="节点级分析：指定 ts_id（如 5），从 node_metrics.csv 取该节点的"
                        "8 个本地信号；与 --run-dir 配合使用。")
    p.add_argument("--node-queue-thresh", type=float, default=15.0,
                   help="节点 collapse 判定: queue > 此阈值持续 N 步即视为局部拥堵起点。默认 15")
    p.add_argument("--node-ratio-thresh", type=float, default=0.7,
                   help="节点 collapse 判定: max_lane_queue_ratio > 此阈值持续 N 步。默认 0.7")
    p.add_argument("--node-collapse-persist", type=int, default=5,
                   help="节点 collapse 判定: 连续多少步保持超阈值。默认 5")

    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.run_dir is not None:
        if args.node_id is not None:
            # 节点级分析
            analyze_single_node(
                run_dir=args.run_dir,
                node_id=args.node_id,
                queue_thresh=args.node_queue_thresh,
                ratio_thresh=args.node_ratio_thresh,
                persist_node_collapse=args.node_collapse_persist,
                persist_steps=args.inflection_persist,
                sigma_mult=args.sigma_mult,
                sg_window=args.sg_window,
                zoom_pre=args.zoom_pre,
                zoom_post=args.zoom_post,
            )
            return
        analyze_single(
            run_dir=args.run_dir,
            mode=args.mode,
            speed_threshold=args.speed_threshold,
            persist_steps_collapse=args.persist_steps,
            persist_steps=args.inflection_persist,
            sigma_mult=args.sigma_mult,
            sg_window=args.sg_window,
            zoom_pre=args.zoom_pre,
            zoom_post=args.zoom_post,
        )
    else:
        out = args.compare_output or (
            Path("outputs/signal_analysis")
            / f"compare_{datetime.now().strftime('%y%m%d-%H%M%S')}"
        )
        analyze_compare(
            run_dirs=list(args.compare),
            out_root=out,
            mode=args.mode,
            speed_threshold=args.speed_threshold,
            persist_steps=args.persist_steps,
            align_pre=args.align_pre,
            align_post=args.align_post,
            sg_window=args.sg_window,
        )


if __name__ == "__main__":
    main()
