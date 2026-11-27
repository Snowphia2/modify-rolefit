"""仅用固定 M/D 轨迹的有功和相角对 IEEE39 响应做聚类。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.spatial.distance import cdist

from role_scene_batch import ROOT as BASE
from role_scene_batch import batch_cases
from role_scene_batch_report import title_for
from role_scene_clusters import FIT_CASES, fit_centers, longest_run, plot, silhouette, topology, write_csv

OUT = BASE.parent / "role_power_angle_signed_v1"
SCALES = ((.2, .1), (1., .5))
PHYSICAL_SCALES = np.array([.01, .5])


def signals(folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(folder / "fixed" / "signals.npz") as raw:
        return raw["time"], raw["power"], raw["theta"]


def angle_window(relative_deg: np.ndarray, time: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = trapezoid(relative_deg, time, axis=0) / (time[-1] - time[0])
    return mean, relative_deg[-1] - relative_deg[0], np.ptp(relative_deg, axis=0)


def measurements(actual: tuple, normal: tuple, pset: np.ndarray, window: float,
                 stride: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t, power, theta = actual
    ref_t, ref_power, ref_theta = normal
    # 同一电气矩阵、同一时间的无扰动分支作为参考。
    delta_power = power - np.stack([np.interp(t, ref_t, col) for col in ref_power.T], axis=1)
    phase = theta - np.stack([np.interp(t, ref_t, col) for col in ref_theta.T], axis=1)
    relative_deg = np.rad2deg(phase - phase.mean(axis=1, keepdims=True))
    ends = np.arange(99 if stride == .1 else 95, int(np.floor(10 * (t[-1] + 1e-8))) + 1,
                     round(10 * stride)) / 10
    features, energies, angle_details = [], [], []
    for end in ends:
        indices = slice(np.searchsorted(t, end - window - 1e-8), np.searchsorted(t, end + 1e-8))
        interval = t[indices]
        avg_p = trapezoid(delta_power[indices], interval, axis=0) / (interval[-1] - interval[0])
        mean, change, swing = angle_window(relative_deg[indices], interval)
        features.append(np.stack((avg_p / pset, mean), axis=1))
        energies.append(trapezoid(delta_power[indices], interval, axis=0) / 1e6)
        angle_details.append(np.stack((change, swing), axis=1))
    return ends, np.asarray(features), np.asarray(energies), np.asarray(angle_details)


def fit(data: dict, width: float) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    train_rows, validation_rows = [], []
    for case, (ends, raw, _, _) in data.items():
        fit_mask = (ends > 10.) & (ends <= 14.)
        if case in FIT_CASES:
            train_rows.append(raw[fit_mask])
        elif not case.startswith("normal"):
            validation_rows.append(raw[fit_mask][::5 if width == .2 else 1])
    train = np.arcsinh(np.concatenate(train_rows).reshape(-1, 2) / PHYSICAL_SCALES)
    mu, scale = train.mean(axis=0), train.std(axis=0)
    train = (train - mu) / scale
    holdout = (np.arcsinh(np.concatenate(validation_rows).reshape(-1, 2) / PHYSICAL_SCALES) - mu) / scale
    centers = {k: fit_centers(train, k) for k in (2, 3, 4, 5)}
    scores = {k: silhouette(holdout, cdist(holdout, m).argmin(axis=1)) for k, m in centers.items()}
    return mu, scale, centers, scores


def select_snapshots(ends: np.ndarray, labels: np.ndarray, coexists: np.ndarray) -> tuple[tuple[float, str], ...]:
    # 选一组可横向对照的时点，并包含三组共存最均衡的窗口。
    pool = np.flatnonzero(coexists & (ends > 10.) & (ends <= 13.5))
    if pool.size:
        counts = np.array([np.bincount(labels[i], minlength=3) for i in pool])
        balanced = pool[counts.min(axis=1) == counts.min(axis=1).max()]
        middle = float(ends[balanced[len(balanced)//2]])
    else:
        middle = 11.
    chosen = []
    for time, label in ((ends[0], "Pre-disturbance"), (10.1, ""), (middle, ""),
                        (10.5, ""), (12.4, ""), (13.5, ""), (11.6, ""), (12.8, "")):
        if time > ends[-1] + 1e-8:
            continue
        value = float(ends[np.argmin(np.abs(ends-time))])
        if value not in dict(chosen):
            chosen.append((value, label))
        if len(chosen) == 6:
            break
    return tuple(sorted(chosen))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--features-only", action="store_true", help="Export signed features without K-means")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    graph, buses, pset = topology()
    cases = batch_cases()
    with (BASE / "scenarios.csv").open() as f:
        base_table = {row["case"]: row for row in csv.DictReader(f)}
    references = {path: signals(BASE / path) for path in sorted({row["energy_reference"] for row in base_table.values()})}
    actual = {case: signals(BASE / case) for case in cases}
    summaries, window_rows, model_data, figures = [], [], {}, []
    for width, stride in SCALES:
        data = {case: measurements(a, references[base_table[case]["energy_reference"]], pset, width, stride)
                for case, a in actual.items()}
        if args.features_only:
            for case, (ends, raw, energy, details) in data.items():
                for t, variables, mj, angles in zip(ends, raw, energy, details, strict=True):
                    for i, bus in enumerate(buses):
                        window_rows.append(dict(case=case, window_s=width, end_s=t, vsg=i+1,
                                                bus=bus if bus != 40 else "T→39",
                                                signed_delta_p_fraction=variables[i, 0], mean_relative_angle_deg=variables[i, 1],
                                                relative_angle_change_deg=angles[i, 0], angle_swing_deg=angles[i, 1],
                                                signed_energy_mj=mj[i]))
            continue
        mu, scale, centers, scores = fit(data, width)
        model = centers[3]
        raw_center = PHYSICAL_SCALES * np.sinh(model * scale + mu)
        model_data[str(width)] = dict(stride_s=stride, fit_cases=FIT_CASES, silhouette=scores,
                                      center=mu.tolist(), scale=scale.tolist(),
                                      centroids_standardized=model.tolist(), centroids_physical=raw_center.tolist())
        selected = []
        for case, (ends, raw, energy, details) in data.items():
            x = (np.arcsinh(raw / PHYSICAL_SCALES) - mu) / scale
            labels = cdist(x.reshape(-1, 2), model).argmin(axis=1).reshape(len(ends), 10)
            counts = np.array([np.bincount(row, minlength=3) for row in labels])
            coexist = counts.min(axis=1) > 0
            keep = (ends > 10.) & (ends <= 13.5)
            balanced = counts.min(axis=1) >= 2
            assessment = labels[keep]
            visited_three = [i+1 for i in range(10) if len(set(assessment[:, i])) == 3]
            row = dict(case=case, window_s=width, status=base_table[case]["status"],
                       fitted_case=case in FIT_CASES, assessed_windows=int(keep.sum()),
                       three_windows=int(coexist[keep].sum()), longest_three_windows=longest_run(coexist[keep]),
                       balanced_windows=int(balanced[keep].sum()),
                       longest_balanced_windows=longest_run(balanced[keep]),
                       switching_vsgs=int(np.any(np.diff(assessment, axis=0), axis=0).sum()),
                       vsgs_visiting_all_three=" ".join(map(str, visited_three)),
                       after20_three_windows=int(coexist[ends > 20.].sum()))
            summaries.append(row)
            selected.append((row, ends, labels, coexist))
            for t, label, variables, mj, angles in zip(ends, labels, raw, energy, details, strict=True):
                for i, bus in enumerate(buses):
                    window_rows.append(dict(case=case, window_s=width, end_s=t, vsg=i+1,
                                            bus=bus if bus != 40 else "T→39", group=f"P{label[i]}",
                                            signed_delta_p_fraction=variables[i, 0], mean_relative_angle_deg=variables[i, 1],
                                            relative_angle_change_deg=angles[i, 0], angle_swing_deg=angles[i, 1],
                                            signed_energy_mj=mj[i]))
        selected.sort(key=lambda item: (item[0]["longest_balanced_windows"], item[0]["three_windows"]), reverse=True)
        if width != .2:
            selected = [entry for entry in selected if entry[0]["status"] == "complete"
                        and not entry[0]["fitted_case"] and not entry[0]["case"].startswith("normal")][:8]
        for summary, ends, labels, coexists in selected:
            case = summary["case"]
            suffix = "_1s" if width != .2 else ""
            plot(out, case, ends, labels, buses, graph, windows=select_snapshots(ends, labels, coexists),
                 headline=title_for(cases[case]), window_s=width, suffix=suffix,
                 scenario_path=BASE / case / "fixed" / "scenario.json", cluster_names=("P0", "P1", "P2"))
            figures.append(f"| {case} | {width:g} | {summary['three_windows']} | {summary['balanced_windows']} |"
                           f" [拓扑快照]({case}_topology{suffix}.png) |")
        print(f"{width:g} s: {len(data)} scenarios, {len(selected)} plots", flush=True)
    if args.features_only:
        write_csv(out / "signed_angle_windows.csv", window_rows)
        return
    write_csv(out / "scenario_screen.csv", summaries)
    write_csv(out / "window_groups.csv", window_rows)
    (out / "model.json").write_text(json.dumps(model_data, indent=2) + "\n")
    (out / "figures.md").write_text("# 有功与相角分类拓扑图\n\n"
                                    "| 工况 | 窗口（秒） | 三组共存窗 | 每组至少两台的窗 | 图 |\n"
                                    "| --- | ---: | ---: | ---: | --- |\n" + "\n".join(figures) + "\n")


if __name__ == "__main__":
    main()
