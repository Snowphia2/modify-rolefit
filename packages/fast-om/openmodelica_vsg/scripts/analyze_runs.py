#!/usr/bin/env python3
"""Streaming analysis of canonical OpenModelica VSG signals."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]


def latest_unique_rows(reader: csv.reader, time_index: int):
    """Keep the final solver row at an event timestamp."""
    pending = None
    pending_time = -math.inf
    for row in reader:
        t = float(row[time_index])
        if t < pending_time:
            raise ValueError(f"Raw solver time decreased: {t} after {pending_time}")
        if t > pending_time and pending is not None:
            yield pending
        pending, pending_time = row, t
    if pending is not None:
        yield pending


def diagnose_raw(raw_csv: Path, output: Path) -> dict:
    """Check port KCL and component energy accounting on a full-variable CSV."""
    topology = json.loads((ROOT / "data/extracted/topology.json").read_text())["electrical"]
    components = json.loads((ROOT / "data/extracted/components.json").read_text())
    controls = json.loads((ROOT / "data/extracted/controls.json").read_text())
    devices = {d["sid"]: d for d in topology["devices"]}
    port_fields: dict[str, str] = {}
    for sid, device in devices.items():
        for terminal in device["terminals"]:
            port = terminal["port"]
            side, phase = port.split("#")[1].split(":")
            kind = device["kind"]
            if kind == "Three-Phase PI Section Line":
                field = f"line_{sid}.{'a' if side == 'lconn' else 'b'}[{phase}].i"
            elif kind == "Three-Phase Transformer (Two Windings)":
                field = f"transformer_{sid}.{'p1' if side == 'lconn' else 'p2'}[{phase}].i"
            elif kind == "Three-Phase Parallel RLC Load":
                field = f"load_{sid}.p[{phase}].i"
            elif kind == "VSG subsystem":
                field = f"branch_{sid}.n[{phase}].i"
            else:
                field = f"fault_{sid}.p[{phase}].i"
            port_fields[port] = field
    nets = [{"id": net["id"], "fields": [port_fields[p] for p in net["ports"] if p in port_fields]}
            for net in topology["nets"]]
    assert len(nets) == 120 and all(n["fields"] for n in nets)

    lines = components["lines"]
    loads = components["loads"]
    transformers = components["transformers"]
    machine_sids = [m["sid"] for m in controls["machines"]]
    assert len(machine_sids) == 10
    assert all(x["resolved"]["InductivePower"] == 0 and
               x["resolved"]["CapacitivePower"] == 0 for x in loads)
    line_parameters = []
    for item in lines:
        p = item["resolved"]
        scale = p["Length"]
        def matrix(pair: list[float]) -> list[list[float]]:
            pos, zero = pair
            return [[scale*((zero+2*pos)/3 if i == j else (zero-pos)/3)
                     for j in range(3)] for i in range(3)]
        line_parameters.append((item["sid"], matrix(p["Resistances"]),
                                matrix(p["Inductances"]), matrix(p["Capacitances"])))

    def quad(values: list[float], matrix: list[list[float]]) -> float:
        return sum(values[i]*matrix[i][j]*values[j] for i in range(3) for j in range(3))

    with raw_csv.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        index = {name: i for i, name in enumerate(header)}
        required = {name for net in nets for name in net["fields"]}
        for sid in machine_sids:
            for k in range(1, 4):
                required.update((f"source_{sid}.p[{k}].v", f"source_{sid}.p[{k}].i",
                                 f"branch_{sid}.i[{k}]"))
        for sid, _, _, _ in line_parameters:
            for k in range(1, 4):
                required.update((f"line_{sid}.iSeries[{k}]", f"line_{sid}.a[{k}].v",
                                 f"line_{sid}.b[{k}].v"))
        for item in loads:
            for k in range(1, 4):
                required.add(f"load_{item['sid']}.p[{k}].v")
        for item in transformers:
            for k in range(1, 4):
                required.update((f"transformer_{item['sid']}.{name}[{k}]"
                                 for name in ("i1", "i2", "iMagL", "vCore")))
        for k in range(1, 4):
            required.update((f"fault_2725.p[{k}].v", f"fault_2725.p[{k}].i"))
        missing = required - set(index)
        if missing:
            raise ValueError(f"Full-variable CSV missing {len(missing)} fields: {sorted(missing)[:12]}")

        residuals = []
        normalized = []
        max_by_net = {net["id"]: 0.0 for net in nets}
        first_energy = None
        previous = None
        source_integral = 0.0
        diss_integral = 0.0
        count = 0
        last_time = -math.inf
        for row in latest_unique_rows(reader, index["time"]):
            t = float(row[index["time"]])
            last_time = t
            cache: dict[str, float] = {}
            def value(name: str) -> float:
                if name not in cache:
                    cache[name] = float(row[index[name]])
                return cache[name]
            for net in nets:
                currents = [value(name) for name in net["fields"]]
                residual = abs(sum(currents))
                residuals.append(residual)
                normalized.append(residual / max(1.0, sum(abs(x) for x in currents)))
                max_by_net[net["id"]] = max(max_by_net[net["id"]], residual)

            supplied = 0.0
            dissipated = 0.0
            stored = 0.0
            for sid in machine_sids:
                supplied -= sum(value(f"source_{sid}.p[{k}].v") * value(f"source_{sid}.p[{k}].i")
                                for k in range(1, 4))
                currents = [value(f"branch_{sid}.i[{k}]") for k in range(1, 4)]
                dissipated += 0.01 * sum(i*i for i in currents)
                stored += 0.0005 * sum(i*i for i in currents)
            for sid, resistance, inductance, capacitance in line_parameters:
                current = [value(f"line_{sid}.iSeries[{k}]") for k in range(1, 4)]
                va = [value(f"line_{sid}.a[{k}].v") for k in range(1, 4)]
                vb = [value(f"line_{sid}.b[{k}].v") for k in range(1, 4)]
                dissipated += quad(current, resistance)
                stored += 0.5*quad(current, inductance) + 0.25*(quad(va, capacitance) +
                                                                  quad(vb, capacitance))
            for item in loads:
                p = item["resolved"]
                conductance = p["ActivePower"] / p["NominalVoltage"]**2
                dissipated += conductance * sum(value(f"load_{item['sid']}.p[{k}].v")**2
                                                  for k in range(1, 4))
            for item in transformers:
                p, raw = item["resolved"], item["raw"]
                s, f = p["NominalPower"]
                w1, w2 = p["Winding1"], p["Winding2"]
                z1 = (3 if raw["Winding1Connection"] == "Delta (D1)" else 1)*w1[0]**2/s
                z2 = w2[0]**2/s
                r1, l1 = w1[1]*z1, w1[2]*z1/(2*math.pi*f)
                r2, l2 = w2[1]*z2, w2[2]*z2/(2*math.pi*f)
                rm, lm = p["Rm"]*z1, p["Lm"]*z1/(2*math.pi*f)
                sid = item["sid"]
                i1 = [value(f"transformer_{sid}.i1[{k}]") for k in range(1, 4)]
                i2 = [value(f"transformer_{sid}.i2[{k}]") for k in range(1, 4)]
                im = [value(f"transformer_{sid}.iMagL[{k}]") for k in range(1, 4)]
                vc = [value(f"transformer_{sid}.vCore[{k}]") for k in range(1, 4)]
                dissipated += (r1*sum(i*i for i in i1) + r2*sum(i*i for i in i2) +
                               sum(v*v for v in vc)/rm)
                stored += 0.5*(l1*sum(i*i for i in i1) + l2*sum(i*i for i in i2) +
                               lm*sum(i*i for i in im))
            dissipated += sum(value(f"fault_2725.p[{k}].v") * value(f"fault_2725.p[{k}].i")
                              for k in range(1, 4))
            if not all(math.isfinite(x) for x in (supplied, dissipated, stored)):
                raise ValueError(f"Nonfinite energy quantity at t={t}")
            if first_energy is None:
                first_energy = stored
            if previous is not None:
                old_t, old_source, old_dissipation = previous
                source_integral += (supplied + old_source)*(t-old_t)/2
                diss_integral += (dissipated + old_dissipation)*(t-old_t)/2
            previous = (t, supplied, dissipated)
            count += 1
    energy_change = stored - first_energy
    balance = source_integral - diss_integral - energy_change
    run_metadata_path = raw_csv.parent / "run.json"
    run_metadata = json.loads(run_metadata_path.read_text()) if run_metadata_path.exists() else {}
    report = {"raw_csv": str(raw_csv), "source_component_sha256":
              run_metadata.get("file_sha256", {}).get("modelica/VSG39/Components.mo"),
              "start_s": 0, "end_s": last_time,
              "unique_samples": count, "nets": len(nets),
              "kcl_max_abs_A": max(residuals), "kcl_median_abs_A": statistics.median(residuals),
              "kcl_max_normalized": max(normalized),
              "kcl_worst_nets_A": sorted(max_by_net.items(), key=lambda pair: -pair[1])[:10],
              "source_energy_J": source_integral, "dissipated_energy_J": diss_integral,
              "stored_energy_change_J": energy_change, "energy_balance_residual_J": balance,
              "energy_balance_relative_to_source": abs(balance)/max(1.0, abs(source_integral)),
              "scope": "Modelica port KCL and constitutive energy accounting; not SPS parity"}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def fieldnames() -> list[str]:
    names = ["time_s"]
    for bus in range(1, 40):
        names += [f"bus{bus:02d}_vllabc_v_{phase}" for phase in "abc"]
    for machine in range(1, 11):
        prefix = f"vsg{machine:02d}_"
        names += [prefix + suffix for suffix in ("omega_rad_s", "theta_rad", "p_w")]
    return names


def analyze(run_dir: Path, output_dir: Path, stride: int, tail_seconds: float) -> dict:
    meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("status") != "completed":
        raise ValueError(f"Run is not completed: {run_dir}")
    dt = float(meta["output_interval_s"])
    if dt <= 0:
        raise ValueError("Invalid output interval")
    raw_csv_path = Path(meta.get("source_raw_csv", ""))
    if not raw_csv_path.is_absolute():
        raw_csv_path = ROOT.parent / raw_csv_path
    raw_metadata_path = raw_csv_path.parent / "run.json"
    raw_metadata = json.loads(raw_metadata_path.read_text()) if raw_metadata_path.exists() else {}
    open_times = {key: value for key, value in raw_metadata.get("fault_final_contact_state", {}).items()
                  if "actualOpenTime" in key}
    recovery_start = max(open_times.values()) if open_times else 10.7
    cycle_seconds = 1 / 60
    if dt >= cycle_seconds / 2:
        raise ValueError("Output interval too coarse for 60 Hz RMS")
    rings: list[deque[tuple[float, float, float]]] = [deque() for _ in range(39)]
    cumulative = [0.0] * 39
    plot = {"time": [], "frequency": [[] for _ in range(10)],
            "angle": [[] for _ in range(10)], "power": [[] for _ in range(10)],
            "rms_time": [], "rms": [[] for _ in range(39)]}
    tail: deque[tuple[float, list[float], list[float], list[float]]] = deque()
    last_time = -math.inf
    count = 0
    with (run_dir / "signals.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        missing = set(fieldnames()) - set(header)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        position = {name: header.index(name) for name in fieldnames()}
        bus_indices = [[position[f"bus{bus:02d}_vllabc_v_{phase}"] for phase in "abc"]
                       for bus in range(1, 40)]
        omega_indices = [position[f"vsg{i:02d}_omega_rad_s"] for i in range(1, 11)]
        theta_indices = [position[f"vsg{i:02d}_theta_rad"] for i in range(1, 11)]
        power_indices = [position[f"vsg{i:02d}_p_w"] for i in range(1, 11)]
        fault_names = [f"fault_branch_iabc_a_{phase}" for phase in "abc"]
        fault_indices = [header.index(name) for name in fault_names] if set(fault_names) <= set(header) else []
        fault_peak = [0.0, 0.0, 0.0]
        recovery_spread_max = 0.0
        recovery_spread_last = None
        time_index = position["time_s"]
        first_time = None
        for row in reader:
            t = float(row[time_index])
            if not math.isfinite(t) or t <= last_time:
                raise ValueError(f"Nonmonotonic or invalid time at row {count + 2}")
            last_time = t
            if first_time is None:
                first_time = t
            frequency = [float(row[j]) / (2 * math.pi) for j in omega_indices]
            theta = [float(row[j]) for j in theta_indices]
            relative_angle = [(x - theta[0]) * 180 / math.pi for x in theta]
            power = [float(row[j]) / 1e6 for j in power_indices]
            if not all(math.isfinite(x) for x in frequency + relative_angle + power):
                raise ValueError(f"Nonfinite machine signal at time {t}")
            if fault_indices:
                if 10 <= t < 10.7:
                    for phase, index_fault in enumerate(fault_indices):
                        fault_peak[phase] = max(fault_peak[phase], abs(float(row[index_fault])))
                if t >= recovery_start:
                    spread = max(frequency) - min(frequency)
                    recovery_spread_max = max(recovery_spread_max, spread)
                    recovery_spread_last = spread
            for bus, indices in enumerate(bus_indices):
                v = [float(row[j]) for j in indices]
                square = sum(x*x for x in v) / 3
                if not math.isfinite(square):
                    raise ValueError(f"Nonfinite bus voltage at time {t}")
                ring = rings[bus]
                if ring:
                    previous_t, previous_square, _ = ring[-1]
                    cumulative[bus] += (previous_square + square)*(t-previous_t)/2
                ring.append((t, square, cumulative[bus]))
                start = t - cycle_seconds
                while len(ring) > 1 and ring[1][0] <= start:
                    ring.popleft()
            if count % stride == 0:
                plot["time"].append(t)
                for i in range(10):
                    plot["frequency"][i].append(frequency[i])
                    plot["angle"][i].append(relative_angle[i])
                    plot["power"][i].append(power[i])
                if t - first_time >= cycle_seconds:
                    plot["rms_time"].append(t)
                    for bus in range(39):
                        ring = rings[bus]
                        t0, s0, c0 = ring[0]
                        t1, s1, _ = ring[1]
                        start = t - cycle_seconds
                        fraction = (start-t0)/(t1-t0)
                        start_square = s0 + (s1-s0)*fraction
                        start_integral = c0 + (s0+start_square)*(start-t0)/2
                        plot["rms"][bus].append(math.sqrt(max(0.0, cumulative[bus]-start_integral)
                                                          /cycle_seconds) / 1000)
            tail.append((t, frequency, relative_angle, power))
            while tail and tail[0][0] < t - tail_seconds:
                tail.popleft()
            count += 1
    if not count or len(tail) < 2:
        raise ValueError("Insufficient samples")
    output_dir.mkdir(parents=True, exist_ok=True)
    t0, f0, a0, _ = tail[0]
    t1, f1, a1, _ = tail[-1]
    freq_spread = [max(item[1]) - min(item[1]) for item in tail]
    summary = {"run_dir": str(run_dir), "case_id": meta["case_id"],
               "source_slx_sha256": meta["source_slx_sha256"],
               "initialization_mode": meta["initialization_mode"],
               "analyzed_utc": datetime.now(timezone.utc).isoformat(),
               "samples": count, "start_s": plot["time"][0], "end_s": last_time,
               "rms_method": "time-weighted trapezoidal one-cycle RMS of three line-to-line channels at 60 Hz",
               "tail_window_s": [t0, t1],
               "frequency_spread_last_hz": freq_spread[-1],
               "frequency_spread_tail_max_hz": max(freq_spread),
               "machines": {}, "figures": []}
    controls = json.loads((ROOT / "data/extracted/controls.json").read_text())
    damping = controls["common_script_parameters"]["D"]["value"]
    control_by_index = {m["index"]: m for m in controls["machines"]}
    for i in range(10):
        f = [item[1][i] for item in tail]
        p = [item[3][i] for item in tail]
        mean_frequency = sum(f)/len(f)
        mean_power = sum(p)/len(p)
        control_params = control_by_index[i+1]["parameters"]
        predicted_power = (control_params["Pset_W"]["value"] -
                           damping*(2*math.pi*mean_frequency -
                                    control_params["omega_base_rad_s"]["value"])/
                           control_params["power_gain"]["value"])/1e6
        summary["machines"][f"vsg{i+1:02d}"] = {
            "frequency_last_hz": f1[i], "frequency_tail_mean_hz": mean_frequency,
            "frequency_tail_range_hz": [min(f), max(f)],
            "relative_angle_last_deg": a1[i],
            "relative_angle_tail_change_deg": a1[i] - a0[i],
            "relative_angle_tail_slope_deg_s": (a1[i] - a0[i]) / (t1 - t0),
            "power_tail_mean_MW": mean_power,
            "power_tail_peak_to_peak_MW": max(p) - min(p),
            "power_from_quasisteady_droop_MW": predicted_power,
            "power_droop_residual_MW": mean_power - predicted_power}
    last_bus_rms = {f"bus{i+1:02d}": plot["rms"][i][-1] for i in range(39)}
    summary["bus_voltage_last_rms_kV"] = last_bus_rms
    summary["bus_voltage_last_rms_range_kV"] = [min(last_bus_rms.values()),
                                                 max(last_bus_rms.values())]
    if fault_indices:
        summary["fault_nominal_window_s"] = [10.0, 10.7]
        summary["fault_current_peak_abs_A"] = dict(zip("abc", fault_peak))
        summary["fault_actual_open_times_s"] = open_times
        summary["post_fault_recovery_start_s"] = recovery_start
        summary["post_fault_frequency_spread_max_hz"] = recovery_spread_max
        summary["post_fault_frequency_spread_last_hz"] = recovery_spread_last

    for key, ylabel, filename in [
        ("frequency", "Frequency (Hz)", "frequency.png"),
        ("angle", "Angle relative to VSG 1 (deg)", "relative_angle.png"),
        ("power", "Instantaneous active power (MW)", "power.png")]:
        fig, axis = plt.subplots(figsize=(11, 5.5), constrained_layout=True)
        for i, series in enumerate(plot[key], 1):
            axis.plot(plot["time"], series, linewidth=0.9, label=f"VSG {i}")
        axis.set(xlabel="Time (s)", ylabel=ylabel, title=f"{meta['case_id']} — {key}")
        axis.grid(alpha=0.25)
        axis.legend(ncol=5, fontsize=8, loc="best")
        fig.savefig(output_dir / filename, dpi=150)
        plt.close(fig)
        summary["figures"].append(filename)

    fig, axis = plt.subplots(figsize=(11, 7), constrained_layout=True)
    image = axis.imshow(plot["rms"], origin="lower", aspect="auto", interpolation="nearest",
                        extent=[plot["rms_time"][0], plot["rms_time"][-1], 0.5, 39.5])
    axis.set(xlabel="Time (s)", ylabel="Measurement bus label", title="One-cycle line-voltage RMS (kV)")
    fig.colorbar(image, ax=axis, label="kV line-to-line")
    fig.savefig(output_dir / "bus_voltage_rms.png", dpi=150)
    plt.close(fig)
    summary["figures"].append("bus_voltage_rms.png")
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, nargs="?",
                        help="Directory containing signals.csv and metadata.json")
    parser.add_argument("--diagnostic-raw", type=Path,
                        help="Analyze full-variable OpenModelica CSV for KCL and energy accounting")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--plot-stride", type=int, default=10)
    parser.add_argument("--tail-seconds", type=float, default=0.5)
    args = parser.parse_args()
    if args.diagnostic_raw is not None:
        output = args.output_dir or ROOT / "build" / "reports"
        report = diagnose_raw(args.diagnostic_raw.resolve(),
                              output.resolve() / (args.diagnostic_raw.parent.name + "_kcl_energy.json"))
        print(json.dumps(report, ensure_ascii=False))
        return
    if args.run_dir is None:
        parser.error("run_dir is required unless --diagnostic-raw is supplied")
    if args.plot_stride < 1 or args.tail_seconds <= 0:
        parser.error("plot stride and tail seconds must be positive")
    run_dir = args.run_dir.resolve()
    result = analyze(run_dir, (args.output_dir or run_dir / "analysis").resolve(),
                     args.plot_stride, args.tail_seconds)
    print(json.dumps({"case_id": result["case_id"], "samples": result["samples"],
                      "end_s": result["end_s"],
                      "frequency_spread_last_hz": result["frequency_spread_last_hz"],
                      "frequency_spread_tail_max_hz": result["frequency_spread_tail_max_hz"]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
