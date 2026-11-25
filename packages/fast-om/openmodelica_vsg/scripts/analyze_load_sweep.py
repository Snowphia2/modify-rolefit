#!/usr/bin/env python3
"""Analyze native CSVs from the frozen ten-VSG bus-8 load sweep."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RATED_V8_KV = 329.14242
RATED_LOAD_MW = 522.0
CYCLE = 1 / 60


def machine_sids() -> list[str]:
    controls = json.loads((ROOT / "data/extracted/controls.json").read_text())
    return [str(item["sid"]) for item in sorted(controls["machines"], key=lambda x: x["index"])]


def cycle_mean(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Time-weighted trailing complete-cycle average, NaN before the first cycle."""
    integral = np.concatenate(([0.0], np.cumsum(np.diff(t) * (x[1:] + x[:-1]) / 2)))
    previous = t - CYCLE
    output = (integral - np.interp(previous, t, integral)) / CYCLE
    output[previous < t[0]] = np.nan
    return output


def halves(t: np.ndarray, x: np.ndarray, lo: float, hi: float) -> float:
    mid = (lo + hi) / 2
    left = np.nanmean(x[(t >= lo) & (t < mid)])
    right = np.nanmean(x[(t >= mid) & (t <= hi)])
    return float(right - left)


def edges(t: np.ndarray, x: np.ndarray, lo: float, hi: float) -> float:
    a = np.nanmean(x[(t >= lo) & (t < lo + 1)])
    b = np.nanmean(x[(t >= hi - 1) & (t <= hi)])
    return float(b - a)


def classify(balance: bool, angle_slip: bool, low_buses: list[int], baseline_ok: bool) -> str:
    if angle_slip:
        result = "失步失稳"
    elif balance:
        result = "同步新平衡但持续低压" if low_buses else "同步新平衡"
    else:
        result = "未充分沉降，需延长"
    if not baseline_ok:
        return "基线未稳；" + ("后窗同步迹象" if balance and not angle_slip else result)
    return result


def window_stats(t: np.ndarray, freq: np.ndarray, angles: np.ndarray,
                 p: np.ndarray, q: np.ndarray | None, rms: np.ndarray,
                 original: np.ndarray, added: np.ndarray, lo: float, hi: float) -> dict:
    m = (t >= lo) & ((t < hi) if hi < t[-1] else (t <= hi))
    if m.sum() < 10:
        raise ValueError(f"Insufficient samples in {lo}-{hi} s")
    spread = np.ptp(freq[m], axis=1)
    angle_drift = [edges(t, angles[:, i], lo, hi) for i in range(10)]
    p_drift = [halves(t, p[:, i], lo, hi) for i in range(10)]
    q_drift = [halves(t, q[:, i], lo, hi) for i in range(10)] if q is not None else None
    valid_rms = rms[m]
    return {
        "window_s": [lo, hi], "samples": int(m.sum()),
        "frequency_mean_hz": float(np.mean(freq[m])),
        "frequency_spread_max_hz": float(np.max(spread)),
        "frequency_spread_mean_hz": float(np.mean(spread)),
        "common_frequency_half_drift_hz": halves(t, freq.mean(axis=1), lo, hi),
        "relative_angle_drift_deg": angle_drift,
        "max_relative_angle_drift_deg": max(abs(x) for x in angle_drift),
        "power_mean_mw": np.nanmean(p[m], axis=0).tolist(),
        "power_half_drift_mw": p_drift,
        "power_cycle_peak_to_peak_mw": np.ptp(p[m], axis=0).tolist(),
        "reactive_mean_mvar": np.nanmean(q[m], axis=0).tolist() if q is not None else None,
        "reactive_half_drift_mvar": q_drift,
        "reactive_cycle_peak_to_peak_mvar": np.ptp(q[m], axis=0).tolist() if q is not None else None,
        "bus_rms_mean_kv": np.nanmean(valid_rms, axis=0).tolist(),
        "bus_rms_half_drift_kv": [halves(t, rms[:, i], lo, hi) for i in range(39)],
        "bus_rms_peak_to_peak_kv": (
            np.nanmax(valid_rms, axis=0) - np.nanmin(valid_rms, axis=0)).tolist(),
        "bus8_rms_mean_kv": float(np.nanmean(valid_rms[:, 7])),
        "bus8_rms_squared_mean_kv2": float(np.nanmean(valid_rms[:, 7] ** 2)),
        "original_load_mean_mw": float(np.nanmean(original[m])),
        "added_load_mean_mw": float(np.nanmean(added[m])),
    }


def analyze_one(run: Path, out: Path) -> dict:
    meta = json.loads((run / "metadata.json").read_text())
    if meta.get("status") != "completed":
        return {"case_id": meta.get("case_id", run.name), "fraction": meta.get("fraction"),
                "classification": "数值失败", "reason": meta.get("failure_class", meta.get("status"))}
    sids = machine_sids()
    names = ["time", "originalLoadP_W", "stepP_W"]
    names += [f"bus{bus:02d}_vll_{phase}_V" for bus in range(1, 40)
              for phase in ("ab", "bc", "ca")]
    names += [f"control_{sid}.{field}" for sid in sids for field in ("omega", "theta")]
    names += [f"measuredP_{sid}" for sid in sids]
    header = pd.read_csv(run / "signals.csv", nrows=0).columns.tolist()
    qnames = [f"measuredQ_{sid}" for sid in sids]
    have_q = all(name in header for name in qnames)
    if have_q:
        names += qnames
    absent = set(names) - set(header)
    if absent:
        raise ValueError(f"Missing signals: {sorted(absent)[:8]}")
    frame = pd.read_csv(run / "signals.csv", usecols=list(dict.fromkeys(names)))
    # The solver may emit several rows at an event; retain its final, right-continuous state.
    frame = frame.drop_duplicates(subset="time", keep="last")
    t = frame["time"].to_numpy()
    if not np.all(np.isfinite(frame.to_numpy())) or np.any(np.diff(t) <= 0):
        raise ValueError("Nonfinite or nonmonotonic solver data")
    if t[0] > 1e-8 or t[-1] + 1e-7 < float(meta["stop_s"]):
        raise ValueError(f"Incomplete interval: {t[0]}-{t[-1]}")
    freq = np.column_stack([frame[f"control_{sid}.omega"].to_numpy() / (2 * math.pi) for sid in sids])
    theta = np.column_stack([frame[f"control_{sid}.theta"].to_numpy() for sid in sids])
    angles = np.rad2deg(np.unwrap(theta - theta[:, :1], axis=0))
    p = np.column_stack([cycle_mean(t, frame[f"measuredP_{sid}"].to_numpy()) / 1e6 for sid in sids])
    q = np.column_stack([cycle_mean(t, frame[name].to_numpy()) / 1e6 for name in qnames]) if have_q else None
    rms = np.empty((len(t), 39))
    for bus in range(1, 40):
        vll = np.column_stack([frame[f"bus{bus:02d}_vll_{phase}_V"].to_numpy()
                                for phase in ("ab", "bc", "ca")])
        squared = np.mean(vll * vll, axis=1)
        rms[:, bus - 1] = np.sqrt(np.maximum(0, cycle_mean(t, squared))) / 1000
    original = cycle_mean(t, frame["originalLoadP_W"].to_numpy()) / 1e6
    added = cycle_mean(t, frame["stepP_W"].to_numpy()) / 1e6
    window_bounds = [(15, 20)] + [(a, a + 5) for a in range(20, int(t[-1]), 5)]
    windows = [window_stats(t, freq, angles, p, q, rms, original, added, a, b)
               for a, b in window_bounds if t[-1] + 1e-7 >= b]
    baseline, late = windows[0], windows[-1]
    adjacent = windows[-2] if len(windows) > 1 else baseline
    base_v = np.asarray(baseline["bus_rms_mean_kv"])
    end_v = np.asarray(late["bus_rms_mean_kv"])
    voltage_ratio = end_v / base_v
    low = (rms < 0.7 * base_v).astype(int)
    step_index = int(np.searchsorted(t, 20))
    angle_excursion = angles[step_index:] - angles[step_index]
    crossing = np.argwhere(np.abs(angle_excursion) >= 360)
    first_crossing = crossing[0] if len(crossing) else None
    vsg3_points = {str(mark): float(angles[int(np.searchsorted(t, mark)), 2])
                   for mark in (20, 30, 35, 40) if t[-1] >= mark}
    vsg3_peak_index = int(np.argmax(angles[step_index:, 2])) + step_index
    pole_slip = {"occurred": bool(len(crossing)),
                 "first_machine": int(first_crossing[1] + 1) if first_crossing is not None else None,
                 "first_time_s": float(t[step_index + first_crossing[0]]) if first_crossing is not None else None,
                 "max_excursion_deg": float(np.max(np.abs(angle_excursion))),
                 "vsg3_relative_angle_at_20_deg": float(angles[step_index, 2]),
                 "vsg3_relative_angle_at_end_deg": float(angles[-1, 2]),
                 "vsg3_relative_angle_checkpoints_deg": vsg3_points,
                 "vsg3_relative_angle_max_deg": float(angles[vsg3_peak_index, 2]),
                 "vsg3_relative_angle_max_time_s": float(t[vsg3_peak_index])}
    longest_low = []
    for bus in range(39):
        low_times = t[(t >= max(20, t[-1] - 5)) & (low[:, bus] > 0)]
        if len(low_times) < 2:
            longest_low.append(0.0)
            continue
        gaps = np.flatnonzero(np.diff(low_times) > 1.5 * np.median(np.diff(t)))
        starts = np.r_[0, gaps + 1]
        ends = np.r_[gaps, len(low_times) - 1]
        longest_low.append(float(max(low_times[e] - low_times[s] for s, e in zip(starts, ends))))
    baseline_ok = bool(baseline["frequency_spread_max_hz"] < 0.01 and
                   abs(baseline["common_frequency_half_drift_hz"]) < 0.005 and
                   baseline["max_relative_angle_drift_deg"] < 0.5 and
                   max(abs(x) for x in baseline["power_half_drift_mw"]) < 5 and
                   (not have_q or max(abs(x) for x in baseline["reactive_half_drift_mvar"]) < 5) and
                   np.max(np.abs(np.asarray(baseline["bus_rms_half_drift_kv"]) / base_v)) < 0.01)
    angle_slip = False
    if len(windows) >= 3:
        previous = np.asarray(windows[-2]["relative_angle_drift_deg"])
        current = np.asarray(late["relative_angle_drift_deg"])
        angle_slip = bool(np.any((np.abs(previous) > 10) & (np.abs(current) > 10) &
                                 (np.sign(previous) == np.sign(current))))
        if not angle_slip:
            final_relative = angles[-1]
            crossed_180 = (np.abs(final_relative) > 180) & (np.abs(current) > 10) & (
                np.sign(final_relative) == np.sign(current))
            angle_slip = bool(np.any(crossed_180))
    p_ok = (max(abs(x) for x in late["power_half_drift_mw"]) < 5 and
            max(late["power_cycle_peak_to_peak_mw"]) < 10)
    q_ok = (q is not None and max(abs(x) for x in late["reactive_half_drift_mvar"]) < 5 and
            max(late["reactive_cycle_peak_to_peak_mvar"]) < 10)
    v_ok = (np.max(np.abs(np.asarray(late["bus_rms_half_drift_kv"]) / base_v)) < 0.01 and
            np.max(np.asarray(late["bus_rms_peak_to_peak_kv"]) / base_v) < 0.02)
    balanced = (late["frequency_spread_max_hz"] < 0.01 and
                abs(late["common_frequency_half_drift_hz"]) < 0.005 and
                late["max_relative_angle_drift_deg"] < 0.5 and p_ok and q_ok and v_ok)
    low_buses = [i + 1 for i, duration in enumerate(longest_low) if duration >= 1]
    classification = classify(balanced, angle_slip, low_buses, baseline_ok)
    previous_oscillation = max(windows[-2]["power_cycle_peak_to_peak_mw"]) if len(windows) > 1 else 0
    current_oscillation = max(late["power_cycle_peak_to_peak_mw"])
    persistent_oscillation = bool(not angle_slip and current_oscillation >= 10 and
                                  current_oscillation >= 0.8 * previous_oscillation)
    summary = {"case_id": meta["case_id"], "fraction": meta["fraction"],
               "raw_csv_sha256": meta.get("raw_csv_sha256"),
               "solver": meta.get("solver"), "output_interval_s": meta.get("output_interval_s"),
               "end_s": float(t[-1]), "classification": classification,
               "baseline_ok": baseline_ok, "reactive_observed": have_q,
               "low_voltage_buses": low_buses,
               "low_voltage_diagnostic": bool(low_buses),
               "pole_slip_event": pole_slip,
               "persistent_oscillation_diagnostic": persistent_oscillation,
               "bus_voltage_ratio_min": float(np.min(voltage_ratio)),
               "bus8_voltage_ratio_to_baseline": float(voltage_ratio[7]),
               "bus8_voltage_ratio_to_rating": float(end_v[7] / RATED_V8_KV),
               "nominal_added_mw": RATED_LOAD_MW * float(meta["fraction"]),
               "actual_added_mw": late["added_load_mean_mw"],
               "original_load_pre_mw": baseline["original_load_mean_mw"],
               "original_load_late_mw": late["original_load_mean_mw"],
               "original_load_change_mw": late["original_load_mean_mw"] - baseline["original_load_mean_mw"],
               "late_common_frequency_change_from_previous_hz": late["frequency_mean_hz"] - adjacent["frequency_mean_hz"],
               "late_bus8_voltage_change_from_previous_kv": late["bus8_rms_mean_kv"] - adjacent["bus8_rms_mean_kv"],
               "late_max_power_change_from_previous_mw": float(np.max(np.abs(
                   np.asarray(late["power_mean_mw"]) - np.asarray(adjacent["power_mean_mw"])))),
               "late_max_reactive_change_from_previous_mvar": float(np.max(np.abs(
                   np.asarray(late["reactive_mean_mvar"]) - np.asarray(adjacent["reactive_mean_mvar"])))) if have_q else None,
               "bus8_original_load_estimated_pre_mw": RATED_LOAD_MW * baseline["bus8_rms_squared_mean_kv2"] / RATED_V8_KV ** 2,
               "bus8_original_load_estimated_late_mw": RATED_LOAD_MW * late["bus8_rms_squared_mean_kv2"] / RATED_V8_KV ** 2,
               "windows": windows}
    out.mkdir(parents=True, exist_ok=True)
    stride = max(1, round(0.01 / float(meta.get("output_interval_s", 0.001))))
    trace_mask = np.flatnonzero(t >= 15)[::stride]
    np.savez_compressed(out / f"{run.name}_trace.npz",
                        time_s=t[trace_mask],
                        frequency_spread_hz=np.ptp(freq[trace_mask], axis=1),
                        bus8_rms_ratio=rms[trace_mask, 7] / base_v[7],
                        actual_added_mw=added[trace_mask],
                        relative_angles_deg=angles[trace_mask])
    (out / f"{run.name}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


def plot_trajectories(summaries: list[dict], output: Path) -> None:
    good = sorted((x for x in summaries if "windows" in x), key=lambda x: x["fraction"])
    if not good:
        return
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, constrained_layout=True)
    fields = [("frequency_spread_hz", "Inter-machine frequency spread", "Hz"),
              ("bus8_rms_ratio", "Bus 8 voltage / own baseline", "ratio"),
              ("actual_added_mw", "Actual added load, cycle average", "MW")]
    overlay_path = ROOT / "results/load_sweep/refinement_analysis/f5_trace.npz"
    for item in good:
        trace = np.load(output / f"{item['case_id']}_trace.npz")
        color = None
        for axis, (field, _, _) in zip(axes, fields):
            line, = axis.plot(trace["time_s"], trace[field], linewidth=1.0,
                              label=f"+{item['fraction'] * 100:g}%", color=color)
            color = line.get_color()
    if overlay_path.exists() and output.name == "analysis":
        refined = np.load(overlay_path)
        for axis, (field, _, _) in zip(axes, fields):
            axis.plot(refined["time_s"], refined[field], color="C6", linestyle="--",
                      linewidth=1.0, label="+500% refined")
    for axis, (_, title, unit) in zip(axes, fields):
        axis.axvline(20, color="black", linestyle=":", linewidth=1)
        axis.set(title=title, ylabel=unit)
        axis.grid(alpha=0.25)
    axes[0].legend(ncol=4, fontsize=8)
    plot_end = max(x["end_s"] for x in good)
    axes[-1].set(xlabel="Time (s)", xlim=(15, plot_end))
    fig.savefig(output / "trajectories.png", dpi=150)
    plt.close(fig)
    for selected_fraction in (4, 5):
        case = next((x for x in good if x["fraction"] == selected_fraction), None)
        if case is None:
            continue
        trace = np.load(output / f"{case['case_id']}_trace.npz")
        fig, axis = plt.subplots(figsize=(11, 5.5), constrained_layout=True)
        for machine in range(1, 10):
            axis.plot(trace["time_s"], trace["relative_angles_deg"][:, machine],
                      linewidth=0.9, label=f"VSG {machine + 1}")
        if selected_fraction == 5 and overlay_path.exists() and output.name == "analysis":
            refined = np.load(overlay_path)
            machine = int(np.argmax(np.abs(trace["relative_angles_deg"][-1])))
            axis.plot(refined["time_s"], refined["relative_angles_deg"][:, machine],
                      color="black", linestyle="--", linewidth=1.3,
                      label=f"refined VSG {machine + 1}")
        axis.axvline(20, color="black", linestyle=":", linewidth=1)
        axis.set(xlabel="Time (s)", ylabel="Angle relative to VSG 1 (deg)",
                 title=f"+{selected_fraction * 100:g}%: unwrapped relative machine angles", xlim=(15, plot_end))
        axis.grid(alpha=0.25)
        axis.legend(ncol=5, fontsize=8)
        fig.savefig(output / f"f{selected_fraction}_relative_angles.png", dpi=150)
        plt.close(fig)


def sampling_sensitivity(source: Path, output: Path) -> dict:
    """Compare 100 us and 1 ms late-window metrics from the same B0 trajectory."""
    columns = pd.read_csv(source, nrows=0).columns.tolist()
    chosen = ["time_s"]
    chosen += [f"vsg{i:02d}_{field}" for i in range(1, 11)
               for field in ("omega_rad_s", "theta_rad", "p_w")]
    chosen += [f"bus{i:02d}_vllabc_v_{phase}" for i in range(1, 40) for phase in "abc"]
    absent = set(chosen) - set(columns)
    if absent:
        raise ValueError(f"Old B0 missing columns: {sorted(absent)[:5]}")
    frame = pd.read_csv(source, usecols=chosen)
    frame = frame[(frame.time_s >= 15) & (frame.time_s <= 20)].reset_index(drop=True)
    def calculate(subset: pd.DataFrame) -> dict:
        t = subset.time_s.to_numpy()
        f = np.column_stack([subset[f"vsg{i:02d}_omega_rad_s"].to_numpy() / (2 * math.pi)
                             for i in range(1, 11)])
        theta = np.column_stack([subset[f"vsg{i:02d}_theta_rad"].to_numpy()
                                 for i in range(1, 11)])
        angles = np.rad2deg(np.unwrap(theta - theta[:, :1], axis=0))
        p = np.column_stack([cycle_mean(t, subset[f"vsg{i:02d}_p_w"].to_numpy()) / 1e6
                             for i in range(1, 11)])
        voltage = []
        for i in range(1, 40):
            v = np.column_stack([subset[f"bus{i:02d}_vllabc_v_{phase}"].to_numpy()
                                 for phase in "abc"])
            voltage.append(np.sqrt(np.maximum(0, cycle_mean(t, np.mean(v * v, axis=1)))) / 1000)
        voltage = np.column_stack(voltage)
        valid = t >= 15 + CYCLE
        return {"samples": len(t), "frequency_spread_max_hz": float(np.ptp(f, axis=1).max()),
                "common_frequency_half_drift_hz": halves(t, f.mean(axis=1), 15, 20),
                "max_relative_angle_drift_deg": max(abs(edges(t, angles[:, i], 15, 20)) for i in range(10)),
                "max_power_half_drift_mw": max(abs(halves(t, p[:, i], 15, 20)) for i in range(10)),
                "max_power_cycle_peak_to_peak_mw": float(np.nanmax(np.ptp(p[valid], axis=0))),
                "bus8_rms_mean_kv": float(np.nanmean(voltage[valid, 7])),
                "bus_rms_max_abs_diff_reference_kv": None,
                "bus_rms_mean_kv": np.nanmean(voltage[valid], axis=0).tolist()}
    fine = calculate(frame)
    coarse = calculate(frame.iloc[::10].copy())
    coarse["bus_rms_max_abs_diff_reference_kv"] = float(np.max(np.abs(
        np.asarray(coarse["bus_rms_mean_kv"]) - np.asarray(fine["bus_rms_mean_kv"]))))
    result = {"source": str(source), "scope": "same B0 15-20 s segment; 1 ms is decimated, not a solver rerun",
              "fine_100us": fine, "coarse_1ms": coarse,
              "limits": "Window metrics only; does not validate EMT transient peaks or step-size convergence."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def render_report(summaries: list[dict], figure: Path) -> None:
    report = ROOT / "reports/load_sweep.md"
    original = report.read_text()
    prefix = original.split("## 各组结果\n", 1)[0]
    ordered = sorted(summaries, key=lambda x: x.get("fraction", 999))
    lines = ["## 各组结果", "", "　　下表的功率均为末五秒周期平均值。原负荷变化量为全部原始电阻负荷相对各组扰动前五秒的差值；Bus 8 电压比例以各组自身基线为分母。", "",
             "| 增幅 | 名义新增 MW | 实际新增 MW | 原负荷变化 MW | Bus 8 电压比例 | 判定 |",
             "|---:|---:|---:|---:|---:|---|"]
    for item in ordered:
        if "windows" not in item:
            lines.append(f"| {item.get('fraction', 0) * 100:g}% | — | — | — | — | {item['classification']} |")
            continue
        lines.append(f"| {item['fraction'] * 100:g}% | {item['nominal_added_mw']:.1f} | "
                     f"{item['actual_added_mw']:.1f} | {item['original_load_change_mw']:+.1f} | "
                     f"{item['bus8_voltage_ratio_to_baseline']:.3f} | {item['classification']} |")
    lines += ["", "　　下表以末五秒窗记录同步及振荡指标。频差为窗内最大机间频差；角漂移为各机相对 VSG1 首末一秒均值差的最大绝对值；$P/Q$ 振幅为周期平均值的最大机组峰峰值。", "",
              "| 增幅 | 最大频差 Hz | 最大角漂移 度 | 最大 P 振幅 MW | 最大 Q 振幅 Mvar | 基线核验 |",
              "|---:|---:|---:|---:|---:|---|"]
    for item in ordered:
        if "windows" not in item:
            continue
        last = item["windows"][-1]
        q = last["reactive_cycle_peak_to_peak_mvar"]
        lines.append(f"| {item['fraction'] * 100:g}% | {last['frequency_spread_max_hz']:.5g} | "
                     f"{last['max_relative_angle_drift_deg']:.4g} | "
                     f"{max(last['power_cycle_peak_to_peak_mw']):.3g} | "
                     f"{max(q):.3g} | {'通过' if item['baseline_ok'] else '未通过'} |" if q else
                     f"| {item['fraction'] * 100:g}% | {last['frequency_spread_max_hz']:.5g} | "
                     f"{last['max_relative_angle_drift_deg']:.4g} | "
                     f"{max(last['power_cycle_peak_to_peak_mw']):.3g} | — | "
                     f"{'通过' if item['baseline_ok'] else '未通过'} |")
    lines += ["", f"　　[分窗比较图]({figure})展示各组五秒均值；[15 至 40 秒轨迹](../results/load_sweep/analysis/trajectories.png)展示机间频差、Bus 8 电压和实际新增功率，[500% 相对角轨迹](../results/load_sweep/analysis/f5_relative_angles.png)展示解缠后的机间滑移。每组逐窗指标与分类保存在[分析 JSON](../results/load_sweep/analysis/summary.json)。", ""]
    if all("windows" in item for item in ordered):
        settled = [x for x in ordered if x["classification"] == "同步新平衡"]
        slipping = [x for x in ordered if x["classification"] == "失步失稳"]
        if settled and slipping:
            upper = max(settled, key=lambda x: x["fraction"])
            failed = min(slipping, key=lambda x: x["fraction"])
            last = failed["windows"][-1]
            lines += ["## 轨迹解释", "",
                      f"　　0% 对照和至 {upper['fraction'] * 100:g}% 的增幅均通过扰动前基线及末窗判据。最大已通过组在末窗的 Bus 8 电压为自身基线的 {upper['bus8_voltage_ratio_to_baseline']:.3f}、额定电压的 {upper['bus8_voltage_ratio_to_rating']:.3f}，实际新增支路功率 {upper['actual_added_mw']:.1f} MW；其十机周期平均功率、电压与相对角已进入判据范围。共同频率保持静态偏差，未出现持续机间滑移。", "",
                      f"　　{failed['fraction'] * 100:g}% 组在 35 至 40 秒仍有 {last['frequency_spread_max_hz']:.3f} Hz 最大机间频差、{last['max_relative_angle_drift_deg']:.1f} 度最大相对角漂移，周期平均有功峰峰值达到 {max(last['power_cycle_peak_to_peak_mw']):.1f} MW。Bus 8 电压末窗均值为 {last['bus8_rms_mean_kv']:.1f} kV，相对自身基线 {failed['bus8_voltage_ratio_to_baseline']:.3f}、额定电压 {failed['bus8_voltage_ratio_to_rating']:.3f}；{len(failed['low_voltage_buses'])}/39 个母线在末窗连续至少一秒低于自身基线的 70%。相对角持续跨越多个周期且机间频率未重新同步，当前候选模型在该增幅下已发生失步失稳，并伴随严重低压。求解器完成至 40 秒，此处不是数值失败。", "",
                      f"　　该组名义新增 {failed['nominal_added_mw']:.0f} MW，但末窗支路表计仅 {failed['actual_added_mw']:.1f} MW，低于 {upper['fraction'] * 100:g}% 组的 {upper['actual_added_mw']:.1f} MW。全部原始电阻负荷末窗功率较自身基线减少 {-failed['original_load_change_mw']:.1f} MW，说明电压下降引发强烈自减载。由于末窗电压仍大幅振荡，功率按支路表计和完整周期平均计算，不能用末窗平均电压的平方替代平均瞬时功率。", "",
                      f"　　初始七组中，通过判据的最大增幅为 {upper['fraction'] * 100:g}%，发生失步失稳的最小增幅为 {failed['fraction'] * 100:g}%。后续加密结果见下一节；源 MATLAB/SPS 模型的一致性仍需另行检验。", ""]
        elif not slipping:
            lines += ["## 轨迹解释", "", "　　所有已完成组均未达到预定失步失稳判据。已测试幅度内的结论限于观察窗口与当前候选模型。", ""]
    if any("windows" not in item for item in ordered):
        lines.append("　　部分场景没有完整轨迹；它们的数值失败或数据缺失不构成物理失稳证据。")
    refinement_path = ROOT / "results/load_sweep/refinement_analysis/summary.json"
    if refinement_path.exists():
        refined = json.loads(refinement_path.read_text())
        refined = sorted((x for x in refined if "windows" in x), key=lambda x: x["fraction"])
        lines += ["", "## 增幅加密与数值设置复核", "",
                  "　　补测 300%、400%，并对 500% 使用相同编译模型、更严格的相对容差和内部最大步长复算。补测组保存在独立目录，不与初始七组混写；三组扰动前基线均通过核验。以下指标均为 35 至 40 秒窗。", "",
                  "| 增幅 | 实际新增 MW | Bus 8 基线比 | 扰动中失步事件 | 40 秒末窗状态 | 冻结分类 |",
                  "|---:|---:|---:|---|---|---|"]
        for item in refined:
            event = item["pole_slip_event"]
            event_text = f"已发生，首次 {event['first_time_s']:.3f} 秒" if event["occurred"] else "未观察到"
            tail_text = ("同步新平衡" if item["classification"] == "同步新平衡" else
                         "持续失步" if item["classification"] == "失步失稳" else "未确认重新同步")
            lines.append(f"| {item['fraction'] * 100:g}% | {item['actual_added_mw']:.1f} | "
                         f"{item['bus8_voltage_ratio_to_baseline']:.3f} | "
                         f"{event_text} | {tail_text} | {item['classification']} |")
        lines += ["", "　　末窗最大机间频差与最大相对角漂移如下，完整分窗数据见[复核分析 JSON](../results/load_sweep/refinement_analysis/summary.json)。", "",
                  "| 增幅 | 最大频差 Hz | 最大角漂移 度 | 最大周期 P 振幅 MW | 持续低压母线数 |",
                  "|---:|---:|---:|---:|---:|"]
        for item in refined:
            late = item["windows"][-1]
            lines.append(f"| {item['fraction'] * 100:g}% | {late['frequency_spread_max_hz']:.5g} | "
                         f"{late['max_relative_angle_drift_deg']:.4g} | "
                         f"{max(late['power_cycle_peak_to_peak_mw']):.3g} | "
                         f"{len(item['low_voltage_buses'])} |")
        by_fraction = {x["fraction"]: x for x in refined}
        if 3 in by_fraction and 4 in by_fraction:
            three, four = by_fraction[3], by_fraction[4]
            late = four["windows"][-1]
            lines += ["",
                      f"　　300% 组满足冻结的基线与末窗条件，实际新增 {three['actual_added_mw']:.1f} MW，Bus 8 电压为自身基线的 {three['bus8_voltage_ratio_to_baseline']:.3f}。400% 组 VSG3 相对 VSG1 的解缠角在 20、30、35、40 秒分别为 "
                      f"{four['pole_slip_event']['vsg3_relative_angle_checkpoints_deg']['20']:.2f}、{four['pole_slip_event']['vsg3_relative_angle_checkpoints_deg']['30']:.2f}、{four['pole_slip_event']['vsg3_relative_angle_checkpoints_deg']['35']:.2f}、{four['pole_slip_event']['vsg3_relative_angle_checkpoints_deg']['40']:.2f} 度；20 至 40 秒净滑移 {four['pole_slip_event']['max_excursion_deg']:.2f} 度，约 {four['pole_slip_event']['first_time_s']:.3f} 秒首次跨过完整 360 度。暂态失步已经发生。末窗仍有 {late['frequency_spread_max_hz']:.4f} Hz 机间频差、{late['max_relative_angle_drift_deg']:.1f} 度角漂移及 {len(four['low_voltage_buses'])}/39 母线持续低压。末窗与前窗未满足连续同向滑移条件，故按冻结规则列为“未充分沉降”；40 秒轨迹尚不能认定重新同步到新稳态，本轮不评价其长时恢复结局。", ""]
        original_five = next((x for x in ordered if x.get("fraction") == 5 and "windows" in x), None)
        refined_five = by_fraction.get(5)
        if original_five and refined_five:
            a, b = original_five["windows"][-1], refined_five["windows"][-1]
            lines += ["　　500% 复算与初始运行使用相同编译二进制和 1 毫秒输出网格。求解相对容差从 $10^{-6}$ 收紧到 $10^{-7}$，内部最大步长从 100 微秒减至 50 微秒；两组均正常到达 40 秒并判为失步失稳。末窗最大频差相差 "
                      f"{abs(a['frequency_spread_max_hz'] - b['frequency_spread_max_hz']):.3g} Hz，最大相对角漂移相差 {abs(a['max_relative_angle_drift_deg'] - b['max_relative_angle_drift_deg']):.3g} 度，Bus 8 RMS 均值相差 {abs(a['bus8_rms_mean_kv'] - b['bus8_rms_mean_kv']):.3g} kV，实际新增支路功率相差 {abs(original_five['actual_added_mw'] - refined_five['actual_added_mw']):.3g} MW。这一组复核支持 500% 失步结论对所测数值设置不敏感，尚不能替代完整网格收敛或源模型对照。", ""]
        lines += ["　　[加密组分窗图](../results/load_sweep/refinement_analysis/comparison.png)、[加密组时序图](../results/load_sweep/refinement_analysis/trajectories.png)与[400% 相对角图](../results/load_sweep/refinement_analysis/f4_relative_angles.png)保存了复核轨迹；初始组[时序图](../results/load_sweep/analysis/trajectories.png)叠加了严格设置下的 500% 虚线。当前离散测试证实至 300% 的已测增幅组达到新平衡、400% 组曾发生暂态失步且在 40 秒未沉降、500% 组持续失步失稳。数值临界增幅没有在本次离散扫描中确定。", ""]
    interrupted_path = ROOT / "results/load_sweep_v1/extended_60/f4/metadata.json"
    if interrupted_path.exists():
        interrupted = json.loads(interrupted_path.read_text())
        if interrupted.get("status") == "interrupted_by_user_scope":
            lines += ["　　曾启动的 400% 组 60 秒延长运行已按任务范围调整中断，未形成完整轨迹，不纳入以上分析或结论。", ""]
    report.write_text(prefix + "\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "results/load_sweep_v1/full")
    parser.add_argument("--output", type=Path, default=ROOT / "results/load_sweep/analysis")
    parser.add_argument("--reference-summary", type=Path,
                        help="Original sweep summary supplying the 0%% control for a refinement batch")
    parser.add_argument("--no-report", action="store_true", help="Keep the original sweep report unchanged")
    parser.add_argument("--sampling-sensitivity", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        cases = [
            ((True, False, [], True), "同步新平衡"),
            ((True, False, [8], True), "同步新平衡但持续低压"),
            ((False, True, [], True), "失步失稳"),
            ((False, True, [8], True), "失步失稳"),
            ((False, False, [], True), "未充分沉降，需延长"),
            ((False, False, [8], True), "未充分沉降，需延长"),
            ((True, False, [], False), "基线未稳；后窗同步迹象"),
        ]
        for inputs, expected in cases:
            assert classify(*inputs) == expected, (inputs, expected)
        print(f"{len(cases)} classification cases passed")
        return
    if args.sampling_sensitivity:
        result = sampling_sensitivity(ROOT / "results/B0_20s_final_v2/signals.csv",
                                      args.output / "sampling_sensitivity.json")
        print(json.dumps({"100us": result["fine_100us"]["samples"],
                          "1ms": result["coarse_1ms"]["samples"]}))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for run in sorted(args.root.iterdir()):
        if not (run / "metadata.json").exists():
            continue
        try:
            summaries.append(analyze_one(run, args.output))
        except (OSError, ValueError, KeyError) as exc:
            summaries.append({"case_id": run.name, "classification": "数值失败",
                              "reason": f"analysis: {exc}"})
    reference = (json.loads(args.reference_summary.read_text())
                 if args.reference_summary else summaries)
    control = next((x for x in reference if x.get("case_id") == "control"), None)
    control_qualified = bool(control and control.get("baseline_ok") and
                             control.get("classification") == "同步新平衡")
    for item in summaries:
        item["control_qualified"] = control_qualified
        if (not control_qualified and item.get("case_id") != "control" and
                "windows" in item):
            item["classification"] = "对照未通过；" + item["classification"]
        if "windows" in item:
            (args.output / f"{item['case_id']}.json").write_text(
                json.dumps(item, ensure_ascii=False, indent=2) + "\n")
    (args.output / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n")
    plot_trajectories(summaries, args.output)
    good = [x for x in summaries if "windows" in x]
    if good:
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
        for item in good:
            w = item["windows"]
            x = [sum(z["window_s"]) / 2 for z in w]
            label = f"+{item['fraction'] * 100:g}%"
            axes[0, 0].plot(x, [z["frequency_spread_max_hz"] for z in w], marker="o", label=label)
            axes[0, 1].plot(x, [z["frequency_mean_hz"] for z in w], marker="o", label=label)
            axes[1, 0].plot(x, [z["bus8_rms_mean_kv"] / w[0]["bus8_rms_mean_kv"] for z in w], marker="o", label=label)
            axes[1, 1].plot(x, [z["added_load_mean_mw"] for z in w], marker="o", label=label)
        for ax, title, unit in zip(axes.flat, ("Inter-machine frequency spread", "Common frequency",
                                         "Bus 8 voltage / own baseline", "Actual added load"),
                                   ("Hz", "Hz", "ratio", "MW")):
            ax.set(title=title, xlabel="Window midpoint (s)", ylabel=unit)
            ax.grid(alpha=0.3)
        axes[0, 0].legend(ncol=2, fontsize=8)
        fig.savefig(args.output / "comparison.png", dpi=150)
        plt.close(fig)
    if not args.no_report:
        render_report(summaries, Path("../results/load_sweep/analysis/comparison.png"))
    print(json.dumps([{"case": x["case_id"], "classification": x["classification"]}
                      for x in summaries], ensure_ascii=False))


if __name__ == "__main__":
    main()
