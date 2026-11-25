"""对候选工况中的三簇代表 VSG 做同窗单机阻尼干预。"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from config import FAST_OM_DIR

if __name__ == "__main__":
    sys.path.insert(0, str(FAST_OM_DIR))

from role_scene_clusters import features, topology, transformed, write_csv
from role_scene_sweep import Intervention, evaluate_case


def trace_metrics(root: Path, slot: int, start: float) -> dict[str, float]:
    with np.load(root / "signals.npz") as a:
        time, freq, theta = (a[key] for key in ("time", "frequency", "theta"))
    others = np.arange(freq.shape[1]) != slot
    keep = (time >= start - 1e-8) & (time <= start + 4. + 1e-8)
    f = freq[keep][:, others]
    delta = np.abs(f - 60.)
    phase = theta[keep][:, others] - theta[time < start - 1e-8][-1, others]
    integration = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return {
        "peer_peak_freq_error_hz": float(delta.max()),
        "peer_mean_iae_hz_s": float(integration(delta.mean(axis=1), time[keep])),
        "peer_peak_angle_spread_deg": float(np.rad2deg(np.ptp(phase, axis=1)).max()),
    }


def interventions(out: Path, model: dict) -> list[tuple[str, int, int, float]]:
    _, _, pset = topology()
    centers = np.asarray(model["standardized_centers"])
    items = []
    for candidate in model["candidates"]:
        case = candidate["case"]
        times, values = features(out / case / "fixed", pset)
        normalized = (transformed(values.reshape(-1, values.shape[-1])) - model["center"]) / model["scale"]
        distances = cdist(normalized, centers).reshape(len(times), 10, len(centers))
        labels = distances.argmin(axis=2)
        triple = np.flatnonzero((times > 10.) & (times <= 13.5)
                                & np.array([len(set(row)) == 3 for row in labels]))
        groups = np.split(triple, np.flatnonzero(np.diff(triple) > 1) + 1)
        longest = max(groups, key=len)
        if not len(longest):
            continue
        index = longest[len(longest)//2]
        for cluster in range(3):
            members = np.flatnonzero(labels[index] == cluster)
            selected = int(members[distances[index, members, cluster].argmin()])
            items.append((case, cluster, selected, float(times[index])))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    model = json.loads((args.out / "cluster_model.json").read_text())
    jobs = interventions(args.out, model)
    _, attachment, _ = topology()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = []
        for case, cluster, slot, start in jobs:
            for factor, direction in ((.5, "down"), (2., "up")):
                name = f"vsg{slot+1}_d_{direction}"
                pending.append((pool.submit(evaluate_case, case, name, args.out / "interventions",
                                            Intervention(slot, start, start+.5, factor)),
                                case, cluster, slot, start, factor, name))
        for future, case, cluster, slot, start, factor, name in pending:
            future.result()
            reference = trace_metrics(args.out / case / "fixed", slot, start)
            observed = trace_metrics(args.out / "interventions" / case / name, slot, start)
            with (args.out / "interventions" / case / name / "intervention.json").open() as f:
                assert json.load(f)["slot"] == slot
            rows.append(dict(case=case, cluster=cluster, vsg=slot+1,
                             attachment_bus=attachment[slot] if attachment[slot] != 40 else "transformer_to_39",
                             start_s=start, duration_s=.5, damping_factor=factor,
                             **{f"fixed_{key}": value for key, value in reference.items()},
                             **{f"delta_{key}": observed[key]-value for key, value in reference.items()}))
            print(case, name, flush=True)
    write_csv(args.out / "intervention_pairs.csv", rows)


if __name__ == "__main__":
    main()
