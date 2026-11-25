"""
MAPDN 单 sgen 多信号时序可视化

═══════════════════════════════════════════════════════════════════════════
读取 mapdn_visual_diagnostics 跑出来的 run 目录（含 sgen_metrics.csv + metrics.csv），
针对指定 sgen，把 agent 行为 / 本地物理 / 邻居 / 全网状态 在同一时间轴上对齐成多面板图。

设计：
- 采集与绘图分离，本脚本只负责 "读 CSV → 出图"，不复跑环境
- 11 个面板按 4 类分色：AGENT / LOCAL / NEIGHBOR / GLOBAL
- 标注体系沿用 SUMO 风格：红色阴影 + 红线（扰动起点）+ 橙色虚线（首次越界）+ 灰色虚线（安全线）

用法：
    uv run python scripts/mapdn/mapdn_signal_plots.py \\
        --run-dir outputs/mapdn_diag/260514-113835-sweep_m1.0 \\
        --sgen 5

输出：<run-dir>/plots/sgen{N}_signals.png
═══════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")  # ── 无头服务器必须用非交互后端 ──
import matplotlib.pyplot as plt
import pandas as pd


# ════════════════════════════════════════════════════════════════════════════
# 配置：面板分组 + 颜色映射
# ════════════════════════════════════════════════════════════════════════════

# 信号组颜色（精简后）：聚焦 host_bus 物理 + 邻居 + 上游线路潮流
GROUP_COLOR = {
    "LOCAL": "#2ca02c",     # 绿：sgen 本身 + host bus 的物理量（电压/相角/净 P/Q）
    "NEIGHBOR": "#9467bd",  # 紫：一阶邻居 bus 电压
    "LINE": "#17becf",      # 青：上游线路（喂给 host bus 的能量动脉）潮流量
}


@dataclass(frozen=True)
class PanelSpec:
    """一个面板的元信息

    column   : 在合并后 df 中的列名，仅当 derive=None 时使用
    title    : 面板的 ylabel（用英文，避免 CJK 字体缺失渲染成方框）
    group    : 用于上色 + 分组标题
    safety   : 水平参考线（电压安全线、动作上下界等），灰色虚线绘制
    derive   : 派生列函数；当不为 None 时优先使用，column 仅作 key
    """

    column: str
    title: str
    group: str
    safety: tuple[float, ...] = ()
    derive: Callable[[pd.DataFrame], pd.Series] | None = None


# ════════════════════════════════════════════════════════════════════════════
# 拓扑解析：根据 host_bus 找上游 line（辐射网中 to_bus == host_bus 的 line）
# ════════════════════════════════════════════════════════════════════════════


def find_uplink_line_idx(model_path: Path, host_bus: int) -> int:
    """读 pandapower 模型，找上游 line（喂电给 host_bus 的那条）。

    辐射状配电网里，每个非 substation bus 都恰好有一条 "上游" line：to_bus == host_bus。
    """
    import pandapower as pp  # 局部 import：只在用到拓扑时才需要这个重依赖
    net = pp.from_pickle(str(model_path))
    candidates = net.line[net.line["to_bus"] == host_bus]
    if candidates.empty:
        raise ValueError(
            f"在 {model_path} 中找不到 to_bus={host_bus} 的 line（host_bus 是不是 substation？）"
        )
    return int(candidates.index[0])


# ════════════════════════════════════════════════════════════════════════════
# 数据加载：合并 sgen / bus(host) / line(uplink) 4 路信号到一张大表
# ════════════════════════════════════════════════════════════════════════════


def load_data(run_dir: Path, sgen_idx: int, model_path: Path) -> pd.DataFrame:
    """合并 4 路信号源到一张大表（每行一个 step）：

      - sgen_metrics  → 取 sgen_idx 行：action / q_mvar_actual / p_mw / local_vm_pu / 邻居电压
      - bus_metrics   → 取 host_bus 行：净 p_mw / 净 q_mvar / va_degree（host bus 物理状态）
      - line_metrics  → 取上游 line 行：loading_percent / p_from_mw / q_from_mvar（动脉潮流）
    """
    sg_path = run_dir / "sgen_metrics.csv"
    bus_path = run_dir / "bus_metrics.csv"
    line_path = run_dir / "line_metrics.csv"
    for p in (sg_path, bus_path, line_path):
        if not p.exists():
            raise FileNotFoundError(f"缺少必需 CSV：{p}")

    # ── 1. sgen 本体 ──
    sg = pd.read_csv(sg_path)
    sg = sg[sg["sgen_idx"] == sgen_idx].sort_values("step").reset_index(drop=True)
    if sg.empty:
        raise ValueError(f"sgen_idx={sgen_idx} 在 {sg_path} 中不存在")
    host_bus = int(sg["host_bus_id"].iloc[0])

    # ── 2. host bus 的物理状态（电压/相角/净 P/Q）──
    bus = pd.read_csv(bus_path)
    host = bus[bus["bus_idx"] == host_bus][
        ["episode_idx", "step", "p_mw", "q_mvar", "va_degree"]
    ].rename(columns={
        "p_mw": "host_bus_p_mw",
        "q_mvar": "host_bus_q_mvar",
        "va_degree": "host_bus_va_degree",
    })

    # ── 3. 上游 line（动脉）的潮流 ──
    uplink_idx = find_uplink_line_idx(model_path, host_bus)
    line = pd.read_csv(line_path)
    upline = line[line["line_idx"] == uplink_idx][
        ["episode_idx", "step", "loading_percent", "p_from_mw", "q_from_mvar"]
    ].rename(columns={
        "loading_percent": "uplink_loading_pct",
        "p_from_mw": "uplink_p_from_mw",
        "q_from_mvar": "uplink_q_from_mvar",
    })

    # ── 4. 合并 ──
    df = sg.merge(host, on=["step", "episode_idx"], how="left")
    df = df.merge(upline, on=["step", "episode_idx"], how="left")
    # 把上游 line 编号塞进去（绘图标题/标签用）
    df.attrs["host_bus"] = host_bus
    df.attrs["uplink_line_idx"] = uplink_idx
    return df


# ════════════════════════════════════════════════════════════════════════════
# 面板定义：9 个面板（local 5 + neighbor 1 + line 3）
# 选取标准：在物理上能反映"电压越界趋势"的量，去掉冗余 / 行为类信号
# ════════════════════════════════════════════════════════════════════════════


def build_panels() -> list[PanelSpec]:
    """9 个面板，全部是"电网受力"侧的物理量，越界前兆都能看到。"""
    return [
        # ── LOCAL：sgen 自己 + host bus 的物理状态 ─────────────────
        PanelSpec("p_mw", "sgen p_mw (PV active)", "LOCAL"),
        PanelSpec("local_vm_pu", "host bus vm_pu", "LOCAL", safety=(0.95, 1.05)),
        PanelSpec("host_bus_p_mw", "host bus net p_mw", "LOCAL"),
        PanelSpec("host_bus_q_mvar", "host bus net q_mvar", "LOCAL"),
        PanelSpec("host_bus_va_degree", "host bus va_degree (phase angle)", "LOCAL"),
        # ── NEIGHBOR：仅保留邻居 mean ─────────────────────────────
        PanelSpec("neighbor_mean_vm_pu", "neighbor mean vm_pu", "NEIGHBOR", safety=(0.95, 1.05)),
        # ── LINE：上游线路（动脉）潮流 ────────────────────────────
        # 注：case33 数据集 loading_percent 全场 ~0（line 额定容量被设得很大），无判别力，
        # 改用视在功率 |S| = √(p²+q²) 作为电流强度的物理代理（V≈1pu 时 |S| ≈ |I|）
        PanelSpec(
            "uplink_S_mva", "uplink line |S| MVA (apparent power, current proxy)", "LINE",
            derive=lambda df: (df["uplink_p_from_mw"]**2 + df["uplink_q_from_mvar"]**2) ** 0.5,
        ),
        PanelSpec("uplink_p_from_mw", "uplink line p_from_mw (active flow in)", "LINE"),
        PanelSpec("uplink_q_from_mvar", "uplink line q_from_mvar (reactive flow in)", "LINE"),
    ]


def find_first_violation_step(df: pd.DataFrame, disturb_start: int) -> int | None:
    """扰动开始之后，本地 (host bus) 首次越界的 step；找不到返回 None。"""
    post = df[(df["step"] >= disturb_start) & (df["local_violation"])]
    return int(post["step"].iloc[0]) if not post.empty else None


# ════════════════════════════════════════════════════════════════════════════
# 绘图主函数
# ════════════════════════════════════════════════════════════════════════════


def draw_panels(
    df: pd.DataFrame,
    panels: list[PanelSpec],
    save_path: Path,
    *,
    disturb_start: int,
    first_violation_step: int | None,
    title: str,
) -> None:
    """单列多面板时序图。

    标注体系（与 SUMO analyze_collapse_signals 对齐）：
      - 红色阴影：[disturb_start, end] 扰动持续段
      - 红色实线：disturb_start（扰动起点）
      - 橙色虚线：first_violation_step（agent 失稳起点）
      - 灰色虚线：每个面板的 safety lines（电压安全带 / 动作上下界）
    """
    n = len(panels)
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.2 * n), sharex=True, squeeze=False)

    steps = df["step"].to_numpy()
    x_lo, x_hi = int(steps.min()), int(steps.max())

    for i, spec in enumerate(panels):
        ax = axes[i, 0]
        y = spec.derive(df).to_numpy() if spec.derive else df[spec.column].to_numpy()

        ax.plot(steps, y, color=GROUP_COLOR[spec.group], lw=1.4)

        # ── y 轴自适应：按数据范围缩放，避免死板的 ±1 安全线把信号压扁 ──
        y_lo, y_hi = float(y.min()), float(y.max())
        pad = (y_hi - y_lo) * 0.10 if y_hi > y_lo else max(abs(y_hi), 0.01) * 0.5
        y_lo, y_hi = y_lo - pad, y_hi + pad
        ax.set_ylim(y_lo, y_hi)

        # ── 时间标注层（仅竖线，不画整块红色阴影，避免视觉污染）──
        ax.axvline(
            disturb_start, color="red", lw=1.0, alpha=0.7,
            label="disturb start" if i == 0 else None,
        )
        if first_violation_step is not None:
            ax.axvline(
                first_violation_step, color="orange", lw=1.0,
                linestyle="--", alpha=0.85,
                label="first violation" if i == 0 else None,
            )

        # ── 安全参考线（仅画在当前 y 视野内的，超出则跳过避免视觉污染）──
        for sl in spec.safety:
            if y_lo <= sl <= y_hi:
                ax.axhline(sl, color="0.5", lw=0.8, linestyle=":", alpha=0.7)

        ax.set_ylabel(spec.title, fontsize=9)
        ax.tick_params(labelsize=8)
        ax.set_xlim(x_lo, x_hi)
        ax.grid(True, alpha=0.2, lw=0.4)

        if i == 0:
            ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

    axes[-1, 0].set_xlabel("step", fontsize=10)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"[输出] {save_path}")


# ════════════════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════════════════


DEFAULT_MODEL_PATH = Path(
    "packages/MAPDN/mapdn/environments/var_voltage_control/data/case33_3min_final/model.p"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MAPDN 单 sgen 多信号时序图（local / neighbor / uplink-line）"
    )
    parser.add_argument(
        "--run-dir", type=Path, required=True,
        help="mapdn_visual_diagnostics 输出目录（含 sgen / bus / line / metrics CSV）",
    )
    parser.add_argument(
        "--sgen", type=int, default=5,
        help="目标 sgen 索引；case33 范围 0~5，默认 5（网络最弱节点）",
    )
    parser.add_argument(
        "--disturb-start", type=int, default=60,
        help="扰动起始 step；用于画红色竖线",
    )
    parser.add_argument(
        "--start-step", type=int, default=None,
        help=(
            "仅绘制 step >= START_STEP 的窗口（视图层裁剪，不影响 first_violation 计算）。"
            "默认 None = 全量绘制。"
        ),
    )
    parser.add_argument(
        "--end-step", type=int, default=None,
        help=(
            "仅绘制 step <= END_STEP 的窗口（视图层裁剪，不影响 first_violation 计算）。"
            "可与 --start-step 组合使用形成区间 [start, end]。默认 None = 不裁。"
        ),
    )
    parser.add_argument(
        "--model-path", type=Path, default=DEFAULT_MODEL_PATH,
        help="pandapower 模型 model.p 路径（用于推断上游 line 索引）",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="输出 PNG 路径，默认 <run-dir>/plots/sgen{N}_signals.png",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    full_df = load_data(args.run_dir, args.sgen, args.model_path)
    host_bus = full_df.attrs["host_bus"]
    uplink_idx = full_df.attrs["uplink_line_idx"]

    # first_violation 是物理事件 → 始终基于全量数据计算，不受视图窗口影响
    first_v = find_first_violation_step(full_df, args.disturb_start)

    # ── 视图裁剪：[start_step, end_step] 区间，任一端为 None 表示该侧不裁 ──
    lo = args.start_step if args.start_step is not None else int(full_df["step"].min())
    hi = args.end_step   if args.end_step   is not None else int(full_df["step"].max())
    if lo > hi:
        raise ValueError(f"--start-step ({lo}) 不能大于 --end-step ({hi})")

    df = full_df[(full_df["step"] >= lo) & (full_df["step"] <= hi)].reset_index(drop=True)
    df.attrs.update(full_df.attrs)  # filter 后 attrs 会丢，重新挂回去
    if df.empty:
        raise ValueError(
            f"窗口 [{lo}, {hi}] 内无数据"
            f"（实际 step 范围 [{int(full_df['step'].min())}, {int(full_df['step'].max())}]）"
        )
    # first_violation 落在视野外 → 置 None 避免 legend 误导
    if first_v is not None and not (lo <= first_v <= hi):
        first_v = None

    out_path = args.output or (args.run_dir / "plots" / f"sgen{args.sgen}_signals.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    title = (
        f"sgen={args.sgen} (host_bus={host_bus}, uplink_line={uplink_idx})  |  "
        f"{args.run_dir.name}\n"
        f"disturb_start={args.disturb_start}  "
        f"first_violation={first_v if first_v is not None else 'N/A'}"
    )

    draw_panels(
        df, build_panels(), out_path,
        disturb_start=args.disturb_start,
        first_violation_step=first_v,
        title=title,
    )


if __name__ == "__main__":
    main()
