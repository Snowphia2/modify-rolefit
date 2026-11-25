"""用固定簇中心绘制 IEEE39 批量拓扑，并统计有功交换和跨尺度的响应。"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.spatial.distance import cdist

from role_scene_batch import FAULT_BUSES, PREVIOUS, ROOT, batch_cases, bus_matrix_path, matrix_path
from role_scene_clusters import (
    FIT_CASES,
    features,
    fit_centers,
    longest_run,
    plot,
    silhouette,
    topology,
    transformed,
    write_csv,
)
from vsg_bench.specs import ScenarioSpec

SCALES = ((.2, .1), (2., .5))


def classify(values: np.ndarray, model: dict) -> tuple[np.ndarray, np.ndarray]:
    x = (transformed(values.reshape(-1, values.shape[-1])) - np.asarray(model["center"])) / model["scale"]
    centers = np.asarray(model["standardized_centers"])
    return x, cdist(x, centers).argmin(axis=1).reshape(values.shape[:2])


def coarse_model(out: Path, pset: np.ndarray) -> dict:
    rows = []
    for case in FIT_CASES:
        ends, values = features(out / case / "fixed", pset, window_s=2., stride_s=.5, stop_s=14.)
        rows.append(values[(ends >= 12.) & (ends <= 14.)])
    raw = np.concatenate(rows)
    train = transformed(raw.reshape(-1, raw.shape[-1]))
    center, scale = train.mean(axis=0), train.std(axis=0)
    return dict(center=center.tolist(), scale=scale.tolist(),
                standardized_centers=fit_centers((train - center) / scale, 3).tolist(),
                fit_cases=FIT_CASES, feature_window_s=2., stride_s=.5, fit_right_edges_s=[12., 14.])


def phase_stats(trace: dict, ref: dict, case: str, buses: list[int], records: list[dict]) -> dict:
    t = trace["time"]
    events = [10., 10.25, 12., 15., 20., 30., 40., 60.]
    voltage_base = np.median(ref["voltage"][(ref["time"] >= 9.) & (ref["time"] < 10.)], axis=0)
    sampled = t >= 10. - 1e-8
    if not sampled.any():
        return {}
    f = trace["frequency"][sampled]
    theta = trace["theta"][sampled]
    peaks = dict(freq_min_hz=float(f.min()), freq_max_hz=float(f.max()),
                 fleet_freq_spread_peak_hz=float(np.ptp(f, axis=1).max()),
                 fleet_angle_separation_peak_deg=float(np.rad2deg(np.ptp(theta, axis=1).max())),
                 min_bus_voltage_vs_pre_event=float((trace["voltage"][sampled] / voltage_base).min()))
    for left, right in zip(events[:-1], events[1:], strict=True):
        if t[-1] <= left + 1e-8:
            break
        mask = (t >= left - 1e-8) & (t <= right + 1e-8)
        if mask.sum() < 2:
            continue
        times = t[mask]
        actual = trace["power"][mask] / 1e6
        matched = np.stack([np.interp(times, ref["time"], ref["power"][:, i])
                            for i in range(actual.shape[1])], axis=1) / 1e6
        delta = actual - matched
        additional = trapezoid(np.maximum(delta, 0), times, axis=0)
        reduced = trapezoid(np.maximum(-delta, 0), times, axis=0)
        net = trapezoid(actual, times, axis=0)
        imported = trapezoid(np.maximum(-actual, 0), times, axis=0)
        for i, bus in enumerate(buses):
            records.append(dict(case=case, from_s=left, to_s=round(float(times[-1]), 4),
                                vsg=i+1, bus="T→39" if bus == 40 else bus,
                                actual_net_mj=net[i], actual_export_mj=net[i]+imported[i],
                                actual_import_mj=imported[i], additional_export_mj=additional[i],
                                reduced_export_mj=reduced[i], delta_net_mj=additional[i]-reduced[i]))
    return peaks


def display_windows(spec: ScenarioSpec, ends: np.ndarray, labels: np.ndarray,
                    window_s: float) -> tuple[tuple[float, str], ...] | None:
    if window_s == .2:
        if spec.scenario_id in {"fault16_power35_delayed", "power32_down"}:
            return None
        common = np.flatnonzero((ends > 10.1) & (ends <= 13.5)
                                & np.array([len(set(row)) == 3 for row in labels]))
        mid = float(ends[common[len(common) // 2]]) if common.size else 11.
        # 长脉冲的短窗图着重显示扰动刚发生时的演化。
        times = dict.fromkeys((9.9, 10.1, 10.4, mid, 12.4, min(13.5, float(ends[-1]))))
        for extra in (11.5, 12.8):
            if len(times) < 6 and extra <= ends[-1]:
                times[extra] = None
        return tuple((t, "") for t in sorted(times))
    return tuple((t, "") for t in (10., 12., 15., 20., 30., 60.))


def title_for(spec: ScenarioSpec) -> str:
    events = []
    for event in spec.events:
        duration = (event.off_s or spec.task.end_s) - event.on_s
        if event.kind == "three_phase_ground_fault":
            events.append(f"Bus {event.target} fault · {duration * 1000:.0f} ms")
        else:
            events.append(f"Bus {event.target} power {event.amplitude:+g} MW · {duration:g} s")
    return "   /   ".join(events) or "IEEE 39-bus · No disturbance"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    out = args.out
    graph, buses, pset = topology()
    cases = batch_cases()
    models = {0.2: json.loads((PREVIOUS / "cluster_model.json").read_text()), 2.: coarse_model(out, pset)}
    (out / "cluster_models.json").write_text(json.dumps({str(k): v for k, v in models.items()}, indent=2) + "\n")
    refs = {}
    reference_paths = {31: out / "normal_long", **{bus: out / "references" / f"normal_bus{bus}"
                                                    for bus in (16, *FAULT_BUSES)}}
    for bus, path in reference_paths.items():
        with np.load(path / "fixed/signals.npz") as source:
            refs[bus] = {key: source[key] for key in ("time", "power", "voltage")}
    manifest_rows = []
    for bus, control in sorted(reference_paths.items()):
        path = bus_matrix_path(bus, out) / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest_rows.append(dict(bus=bus, phase_voltage_indices=json.dumps(manifest["fault_node_indices"]),
                                  contact_masks=len(manifest["scenarios"]), manifest=str(path),
                                  energy_reference=str(control.relative_to(out))))
    write_csv(out / "fault_matrix_index.csv", manifest_rows)
    base_rows, cluster_rows, window_rows, energy_rows, markers, plot_rows = [], [], [], [], [], []
    for name, spec in cases.items():
        run = out / name / "fixed"
        result_path = run / "result.json"
        if not result_path.exists():
            base_rows.append(dict(case=name, status="missing", requested_end_s=spec.task.end_s))
            continue
        result = json.loads(result_path.read_text())
        horizon = spec.task.end_s
        observed = result["end_s"]
        with np.load(run / "signals.npz") as source:
            trace = {key: source[key] for key in ("time", "power", "frequency", "theta", "voltage")}
        ref_bus = next((event.target for event in spec.events if event.kind == "three_phase_ground_fault"), 31)
        base_rows.append(dict(case=name, status="complete" if observed >= horizon - 1e-6 else "early_stop",
                              requested_end_s=horizon, observed_end_s=round(observed, 6),
                              survived=result["survived"], recovered=result["recovered"], reason=result["reason"],
                              first_slip_s=result["first_slip_s"],
                              matrix_manifest=str(matrix_path(spec, out) / "manifest.json"),
                              energy_reference=str(reference_paths[ref_bus].relative_to(out)),
                              **phase_stats(trace, refs[ref_bus], name, buses, energy_rows)))
        for event in spec.events:
            actual = [item for item in result["event_log"] if item["event_id"] == event.event_id]
            markers.append(dict(case=name, **asdict(event), actual_log=json.dumps(actual)))
        if observed < 9.9:
            continue
        for width, stride in SCALES:
            ends, values = features(run, pset, window_s=width, stride_s=stride, stop_s=horizon)
            if not ends.size:
                continue
            x, labels = classify(values, models[width])
            three = np.array([len(set(row)) == 3 for row in labels], dtype=bool)
            flags = (ends > 10.) & (ends <= 13.5)
            assessment = np.repeat(flags, labels.shape[1])
            label_subset = labels[flags]
            score = silhouette(x[assessment], label_subset.ravel()) if assessment.any() else float("nan")
            early = three[flags]
            clusters = np.bincount(label_subset.ravel(), minlength=3)
            late = ends > 20.
            cluster_rows.append(dict(case=name, window_s=width, stride_s=stride,
                                     assessed_windows=int(flags.sum()), three_clusters=int(early.sum()),
                                     longest_three_windows=longest_run(early),
                                     switching_vsgs=int(np.any(np.diff(label_subset, axis=0) != 0, axis=0).sum()),
                                     total_switches=int(np.count_nonzero(np.diff(label_subset, axis=0))),
                                     c0_count=int(clusters[0]), c1_count=int(clusters[1]), c2_count=int(clusters[2]),
                                     silhouette=None if not np.isfinite(score) else score,
                                     after20_windows=int(late.sum()), after20_three_clusters=int(three[late].sum()),
                                     after20_switching_vsgs=int(np.any(np.diff(labels[late], axis=0) != 0, axis=0).sum())))
            for t, group, row in zip(ends, labels, values, strict=True):
                for i, (label, v) in enumerate(zip(group, row, strict=True)):
                    window_rows.append(dict(case=name, window_s=width, end_s=t, vsg=i+1,
                                            bus="T→39" if buses[i] == 40 else buses[i], cluster=int(label),
                                            peer_freq_rms_hz=v[0], relative_angle_swing_deg=v[1],
                                            mean_signed_delta_p_over_pset=v[2], rms_delta_p_over_pset=v[3]))
            if width == .2 or horizon > 20:
                windows = display_windows(spec, ends, labels, width)
                suffix = "_2s" if width == 2. else ""
                plot(out, name, ends, labels, buses, graph, windows=windows, headline=title_for(spec),
                     window_s=width, suffix=suffix)
                plot_rows.append(f"| {name} | {width:g} | [拓扑快照]({name}_topology{suffix}.png) |")
        print(name, base_rows[-1]["status"], flush=True)
    for filename, records in (("scenarios.csv", base_rows), ("disturbances.csv", markers),
                              ("classification.csv", cluster_rows), ("window_clusters.csv", window_rows),
                              ("active_energy.csv", energy_rows)):
        if records:
            columns = dict.fromkeys(key for record in records for key in record)
            write_csv(out / filename, [dict.fromkeys(columns) | record for record in records])
    (out / "figures.md").write_text("# IEEE39 批量拓扑快照\n\n"
                                     "| 工况 | 聚类窗口（秒） | 图 |\n| --- | ---: | --- |\n"
                                     + "\n".join(plot_rows) + "\n")


if __name__ == "__main__":
    main()
