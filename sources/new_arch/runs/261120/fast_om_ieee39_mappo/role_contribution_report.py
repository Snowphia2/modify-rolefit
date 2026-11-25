"""汇总 IEEE39 单机干预、逐机有功交换和分组参照。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.integrate import trapezoid

from role_scene_clusters import topology, write_csv
from role_contribution_sweep import (
    BASE,
    BLOCKS,
    DURATION,
    FACTORS,
    HORIZON,
    PARAMETERS,
    ROOT,
    block_name,
    run_path,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS = ("peer_frequency_iae", "peer_angle_iae", "voltage_deviation_iae")
REPORTED_METRICS = (*METRICS, "voltage_excursion_iae")
TITLES = ("Peer frequency", "Peer relative angle", "Network voltage")
ACTIONS = tuple((parameter, factor) for parameter in PARAMETERS for factor in FACTORS)


def signals(path: Path) -> dict[str, np.ndarray]:
    with np.load(path / "signals.npz") as raw:
        return {name: raw[name] for name in raw.files}


def loss(trace: dict, sel: np.ndarray, others: np.ndarray, voltage_ref: np.ndarray) -> np.ndarray:
    t = trace["time"][sel]
    frequency = np.abs(trace["frequency"][sel][:, others] - 60.).mean(axis=1)
    theta = trace["theta"][sel][:, others]
    phase_change = np.rad2deg(theta - theta[0])
    phase_spread = np.ptp(phase_change, axis=1)
    deviation = np.abs(trace["voltage"][sel] / voltage_ref - 1.)
    excursion = np.maximum(deviation - .05, 0.).mean(axis=1)
    return trapezoid(np.column_stack((frequency, phase_spread, deviation.mean(axis=1), excursion)), t, axis=0)


def energy(delta: np.ndarray, t: np.ndarray) -> tuple[float, float, float]:
    plus = float(trapezoid(np.maximum(delta, 0), t))
    minus = float(trapezoid(np.maximum(-delta, 0), t))
    return plus, minus, plus - minus


def read_labels() -> dict[tuple[str, float, int], dict]:
    with (BASE / "window_clusters.csv").open() as source:
        return {(r["case"], float(r["end_s"]), int(r["vsg"])): r for r in csv.DictReader(source)
                if float(r["window_s"]) == .2 and (r["case"], float(r["end_s"])) in BLOCKS}


def measure(out: Path) -> tuple[list[dict], list[dict]]:
    labels = read_labels()
    graph, buses, _ = topology()
    import networkx as nx

    paired, observational = [], []
    for case, start in BLOCKS:
        block = block_name(case, start)
        ref_path = BASE / case / "fixed"
        ref = signals(ref_path)
        spec = json.loads((ref_path / "scenario.json").read_text())
        targets = [e["target"] for e in spec["events"]]
        first_bus = next(e["target"] for e in spec["events"] if e["kind"] == "three_phase_ground_fault")
        normal = signals(BASE / "references" / f"normal_bus{first_bus}" / "fixed")
        time = ref["time"]
        sel = (time >= start - 1e-8) & (time <= start + HORIZON + 1e-8)
        t = time[sel]
        voltage_ref = np.median(normal["voltage"][(normal["time"] >= 9.) & (normal["time"] < 10.)], axis=0)
        normal_power = np.column_stack([np.interp(t, normal["time"], col) for col in normal["power"].T])
        deviation = (ref["power"][sel] - normal_power) / 1e6
        for slot, bus in enumerate(buses):
            key = labels[case, start, slot+1]
            cluster = int(key["cluster"])
            other = np.arange(10) != slot
            original_loss = loss(ref, sel, other, voltage_ref)
            tags = dict(case=case, block=block, start_s=start, vsg=slot+1, bus="T→39" if bus == 40 else bus,
                        cluster=cluster, severity_freq_rms=float(key["peer_freq_rms_hz"]),
                        distance_hops=min(nx.shortest_path_length(graph, bus, target) for target in targets))
            above, below, net = energy(deviation[:, slot], t)
            sent, received, _ = energy(ref["power"][sel, slot] / 1e6, t)
            err = np.abs(ref["frequency"][sel][:, other] - 60.).mean(axis=1)
            corr = float(np.corrcoef(deviation[:, slot], err)[0, 1])
            observational.append(dict(**tags, actual_export_mj=sent, actual_import_mj=received,
                                      nominal_extra_export_mj=above, nominal_reduced_export_mj=below,
                                      nominal_net_export_change_mj=net, power_error_time_corr=corr))
            for parameter, factor in ACTIONS:
                path = run_path(out, case, start, slot, parameter, factor)
                trace = signals(path)
                result = json.loads((path / "result.json").read_text())
                completed = len(trace["time"]) >= np.count_nonzero(time <= start + HORIZON + 1e-8)
                mask = (trace["time"] >= start - 1e-8) & (trace["time"] <= start + HORIZON + 1e-8)
                before = time < start - 1e-8
                for key_name in ("time", "frequency", "theta", "power", "voltage"):
                    np.testing.assert_allclose(trace[key_name][:before.sum()], ref[key_name][before], rtol=1e-9, atol=1e-6)
                if completed:
                    np.testing.assert_allclose(trace["time"][mask], t, atol=1e-8)
                    params = ref["applied_parameters"][:len(trace["applied_parameters"])].copy()
                    scheduled = ((trace["parameter_time"] >= start - 1e-9)
                                 & (trace["parameter_time"] < start + DURATION - 1e-9))
                    assert scheduled.sum() == 50
                    params[scheduled, slot, PARAMETERS.index(parameter)] *= factor
                    np.testing.assert_array_equal(trace["applied_parameters"], params)
                    current_loss = loss(trace, mask, other, voltage_ref)
                    delta_p = (trace["power"][mask] - ref["power"][sel]) / 1e6
                    a, b, own_net = energy(delta_p[:, slot], t)
                    pa, pb, peer_net = energy(delta_p[:, other].sum(axis=1), t)
                else:
                    current_loss = np.full(len(REPORTED_METRICS), np.nan)
                    a = b = own_net = pa = pb = peer_net = np.nan
                paired.append(dict(**tags, parameter=parameter, factor=factor,
                                   complete=completed, first_slip_s=result["first_slip_s"],
                                   nominal_parameter=float(ref["applied_parameters"][0, slot, PARAMETERS.index(parameter)]),
                                   **{f"baseline_{k}": float(v) for k, v in zip(REPORTED_METRICS, original_loss, strict=True)},
                                   **{f"gain_{k}": float(v) for k, v in zip(REPORTED_METRICS, original_loss-current_loss, strict=True)},
                                   own_extra_export_mj=a, own_reduced_export_mj=b, own_net_export_change_mj=own_net,
                                   peer_extra_export_mj=pa, peer_reduced_export_mj=pb, peer_net_export_change_mj=peer_net))
        print(block, "verified", flush=True)
    return paired, observational


def colored_labels(score: np.ndarray, labels: np.ndarray) -> np.ndarray:
    groups = np.repeat(np.arange(3), np.bincount(labels, minlength=3))
    result = np.empty_like(labels)
    result[np.argsort(score, kind="stable")] = groups
    return result


def explained(x: np.ndarray, labels: np.ndarray) -> float:
    between = sum(np.sum(x[labels == k], axis=0) @ np.mean(x[labels == k], axis=0) for k in range(3))
    return float(between / np.sum(x*x))


def standardized(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centered = matrix - matrix.mean(axis=0)
    deviation = centered.std(axis=0)
    scale = np.where(deviation > 1e-12, deviation, 1.)
    return (centered / scale).reshape(10, -1), scale


def comparisons(paired: list[dict], out: Path) -> list[dict]:
    rng = np.random.default_rng(420)
    dummy = [row for row in paired if row["parameter"] == "m" and row["factor"] == .5]
    summaries, group_rows = [], []
    for case, start in BLOCKS:
        block = block_name(case, start)
        meta = [row for row in dummy if row["block"] == block]
        labels = np.array([row["cluster"] for row in meta])
        scores = [np.array([row[key] for row in meta]) for key in ("severity_freq_rms", "distance_hops")]
        by_action = [[row for row in paired if row["block"] == block and row["parameter"] == param
                      and row["factor"] == factor] for param, factor in ACTIONS]
        matrix = np.array([[[row[f"gain_{k}"] for k in METRICS] for row in rows]
                           for rows in by_action]).transpose(1, 0, 2)
        doses = np.array([[abs(row["factor"] - 1.) * row["nominal_parameter"] for row in rows]
                          for rows in by_action]).T
        if not np.isfinite(matrix).all():
            print(block, "contains a short trace; omitted from cohesion analysis", flush=True)
            continue
        x, standard = standardized(matrix)
        per_unit, _ = standardized(matrix / doses[..., None])
        true = explained(x, labels)
        shuffled = [rng.permutation(labels) for _ in range(4000)]
        random = np.array([explained(x, permutation) for permutation in shuffled])
        norm_random = np.array([explained(per_unit, permutation) for permutation in shuffled])
        summaries.append(dict(block=block, cluster_sizes="/".join(map(str, np.bincount(labels))),
                              cluster_explained=true, random_median=float(np.median(random)),
                              random_p95=float(np.quantile(random, .95)),
                              random_at_or_above=float((1+(random >= true - 1e-12).sum()) / (1+len(random))),
                              frequency_only_explained=explained(x, colored_labels(scores[0], labels)),
                              distance_only_explained=explained(x, colored_labels(scores[1], labels)),
                              per_unit_cluster_explained=explained(per_unit, labels),
                              per_unit_random_p95=float(np.quantile(norm_random, .95))))
        for cluster in range(3):
            members = labels == cluster
            for action, (parameter, factor) in enumerate(ACTIONS):
                for j, key in enumerate(METRICS):
                    values = matrix[members, action, j]
                    group_rows.append(dict(block=block, cluster=cluster, n_vsg=int(members.sum()),
                                           parameter=parameter, factor=factor, metric=key,
                                           mean_gain=float(values.mean()), min_gain=float(values.min()),
                                           max_gain=float(values.max()), n_improve=int((values > 0).sum())))
        chart(out, block, meta, matrix, standard)
    if group_rows:
        write_csv(out / "cluster_action_summary.csv", group_rows)
    return summaries


def chart(out: Path, block: str, meta: list[dict], x: np.ndarray, scale: np.ndarray) -> None:
    order = sorted(range(len(meta)), key=lambda i: (meta[i]["cluster"], meta[i]["vsg"]))
    norm = (x / np.where(scale > 1e-12, scale, 1.))[order]
    fig, axes = plt.subplots(1, 3, figsize=(11., 5.), layout="constrained")
    for j, ax in enumerate(axes):
        image = ax.imshow(norm[:, :, j], cmap="BrBG", vmin=-3, vmax=3, aspect="auto")
        ax.set_xticks(range(4), [f"{p.upper()} ×{f:g}" for p, f in ACTIONS], fontsize=8)
        ax.set_yticks(range(10), [f"C{meta[i]['cluster']} · VSG{meta[i]['vsg']:02d}" for i in order] if not j else [])
        ax.set_title(TITLES[j], fontsize=11)
        for row in range(1, 10):
            if meta[order[row]]["cluster"] != meta[order[row-1]]["cluster"]:
                ax.axhline(row-.5, color="white", linewidth=2)
    fig.colorbar(image, ax=axes, label="Improvement vs baseline (in action-specific SD)", shrink=.8)
    fig.suptitle(block.replace("_", " "), fontsize=12)
    fig.savefig(out / f"{block}_effects.png", dpi=155)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    paired, obs = measure(args.out)
    write_csv(args.out / "paired_effects.csv", paired)
    write_csv(args.out / "nominal_energy.csv", obs)
    groups = comparisons(paired, args.out)
    if groups:
        write_csv(args.out / "group_comparison.csv", groups)
    energy_groups = []
    fields = ("actual_export_mj", "actual_import_mj", "nominal_extra_export_mj",
              "nominal_reduced_export_mj", "nominal_net_export_change_mj", "power_error_time_corr")
    for case, start in BLOCKS:
        block = block_name(case, start)
        for cluster in range(3):
            rows = [row for row in obs if row["block"] == block and row["cluster"] == cluster]
            energy_groups.append(dict(block=block, cluster=cluster, n_vsg=len(rows),
                                      **{f"mean_{key}": float(np.mean([row[key] for row in rows])) for key in fields}))
    write_csv(args.out / "cluster_energy_summary.csv", energy_groups)


if __name__ == "__main__":
    main()
