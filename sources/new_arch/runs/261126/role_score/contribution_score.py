#!/usr/bin/env python3
"""Continuous contribution score, role quantisation, and a trajectory-crossing test.

Two things this script answers, cheaply:

  1. Is a unit's response *signed* the way its own controller would have to act?
     (power support x angle direction, instead of an unsigned peak-to-peak swing)
  2. Do the resulting P/C/L labels travel with a *unit* (real role) or with the
     *moment* (a severity label wearing a role's clothes)?

Usage
-----
  python contribution_score.py --demo --out out_demo
  python contribution_score.py --run <case_dir> [--run <case_dir> ...] --out out_real
  python contribution_score.py --run <case_dir> --window 30 --stride 30 --event-time 0 \\
         --out out_long

A --run path is either a transient run (``<case>/fixed/signals.npz``) or a
long-horizon run (``<case>/signals.npz``). Only numpy and Pillow are required.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

try:  # plotting is optional
    from PIL import Image, ImageDraw, ImageFont
except Exception:  # pragma: no cover
    Image = None


# --------------------------------------------------------------------------- io
def load_run(folder: Path) -> dict[str, np.ndarray]:
    """Load a signals.npz from either the transient or the long-horizon layout."""
    candidates = (folder / "fixed" / "signals.npz", folder / "signals.npz")
    for path in candidates:
        if path.exists():
            with np.load(path) as raw:
                return {k: np.asarray(raw[k]) for k in raw.files}
    raise FileNotFoundError(f"no signals.npz under {folder}")


def as_2d(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return a[:, None] if a.ndim == 1 else a


# --------------------------------------------------------------------- signals
def system_need(data: dict, dp: np.ndarray, f0: float) -> tuple[np.ndarray, str]:
    """Signed 'how much the system needs power right now' signal.

    Positive = the system is short of power. Two ways to get it:
      * from measured frequency: n = -(f_sys - f0)
      * fallback: n = -sign(sum of unit power deviations)
    """
    if "frequency" in data:
        freq = as_2d(data["frequency"])
        need = -(freq.mean(axis=1) - f0)
        if np.nanmax(np.abs(need)) > 1e-4:
            return need, "frequency"
    total = dp.mean(axis=1)
    return -np.sign(total), "imbalance-sign"


def relative_angle(theta: np.ndarray, active: np.ndarray) -> np.ndarray:
    # keep only online units in the reference so a dropped unit cannot bias it
    w = active.astype(float)
    th = np.where(w > 0, theta, 0.0)
    ref = (th * w).sum(axis=1, keepdims=True) / np.maximum(w.sum(axis=1, keepdims=True), 1.0)
    return theta - ref


def fit_width(x: np.ndarray, n: int, fill: float = 1.0) -> np.ndarray:
    """Some arrays (soc) only cover the controllable units; pad or trim to n."""
    x = as_2d(x)
    if x.shape[1] == n:
        return x
    if x.shape[1] > n:
        return x[:, :n]
    pad = np.full((x.shape[0], n - x.shape[1]), fill)
    return np.concatenate([x, pad], axis=1)


def signed_extremum(x: np.ndarray) -> float:
    """Largest excursion of a window, keeping its sign (degrees, signed)."""
    if x.size == 0:
        return 0.0
    j = int(np.argmax(np.abs(x)))
    return float(x[j])


def headroom(data: dict, k: int, n_units: int) -> np.ndarray:
    """Available ability to act, in [0, 1]."""
    h = np.full(n_units, 0.5)
    if "soc" in data:
        h = np.clip(fit_width(data["soc"], n_units)[k], 0.0, 1.0)
    elif "apparent" in data:
        app = fit_width(data["apparent"], n_units)
        rated = np.maximum(app.max(axis=0), 1e-9)
        h = np.clip(1.0 - app[k] / rated, 0.0, 1.0)
    if "active" in data:
        h = h * fit_width(data["active"], n_units)[k].astype(float)
    return h


def robust_z(x: np.ndarray) -> np.ndarray:
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return (x - med) / (1.4826 * mad + 1e-9)


# ---------------------------------------------------------------------- scoring
def score_windows(
    data: dict,
    window: float,
    stride: float,
    event_time: float,
    baseline_s: float,
    f0: float,
    tau: float,
    w_power: float,
    w_angle: float,
) -> tuple[list[dict], dict]:
    t = np.asarray(data["time"], dtype=float)
    power = as_2d(data["power"])
    n_units = power.shape[1]
    theta = as_2d(data["theta"])

    base_mask = (t >= event_time - baseline_s) & (t < event_time)
    if base_mask.sum() < 2:
        base_mask = np.zeros_like(t, dtype=bool)
        base_mask[: min(10, t.size)] = True
    p_base = power[base_mask].mean(axis=0)
    p_base = np.where(np.abs(p_base) < 1.0, 1.0, p_base)

    active = np.ones_like(power, dtype=bool)
    if "active" in data:
        active = as_2d(data["active"]).astype(bool)

    dp = power - p_base
    need, need_src = system_need(data, dp, f0)
    th_rel = relative_angle(theta, active)
    th_rel = th_rel - th_rel[base_mask].mean(axis=0, keepdims=True)
    th_deg = np.rad2deg(th_rel)

    ends = np.arange(event_time + window, t[-1] + 1e-9, stride)
    rows: list[dict] = []
    # ---- pass 1: raw, signed, per-window quantities (no normalisation yet)
    frames = []
    for end in ends:
        idx = (t > end - window) & (t <= end)
        if idx.sum() < 3:
            continue
        k = int(np.flatnonzero(idx)[-1])
        p_sup = ((dp[idx] / p_base) * need[idx, None]).mean(axis=0)
        a_sup = np.array([signed_extremum(th_deg[idx, i]) for i in range(n_units)])
        frames.append(dict(end=float(end), k=k, p=p_sup, a=a_sup,
                           dpm=100.0 * dp[idx].mean(axis=0) / p_base,
                           h=headroom(data, k, n_units), online=active[k]))
    if not frames:
        return [], dict(need_source=need_src, windows=0, units=n_units,
                        role_counts={r: 0 for r in "PCL"})

    # ---- pass 2: absolute scale.  Centre at ZERO, not at the fleet median:
    # zero is the physical "no contribution" point, so a quiet window stays C
    # instead of being forced to contain one P and one L.
    P = np.array([f["p"] for f in frames])
    A = np.array([f["a"] for f in frames])
    sd_p = max(float(P.std()), 1e-6)
    sd_a = max(float(A.std()), 1e-3)

    for f in frames:
        z = w_power * (f["p"] / sd_p) + w_angle * (f["a"] / sd_a)
        score = np.tanh(z / 2.0)
        labels = np.where(~f["online"] | (f["h"] < 0.10) | (score < -tau), "L",
                          np.where((score >= tau) & (f["h"] >= 0.30), "P", "C"))
        rank = (-score).argsort().argsort() + 1
        for i in range(n_units):
            rows.append(dict(
                window_end_s=round(f["end"], 4),
                unit=i + 1,
                dp_pct=round(float(f["dpm"][i]), 3),
                angle_signed_deg=round(float(f["a"][i]), 3),
                power_support=round(float(f["p"][i]), 6),
                score=round(float(score[i]), 4),
                rank=int(rank[i]),
                headroom=round(float(f["h"][i]), 4),
                role=str(labels[i]),
            ))

    summary = dict(need_source=need_src, windows=len(rows) // max(n_units, 1), units=n_units,
                   role_counts={r: sum(1 for x in rows if x["role"] == r) for r in "PCL"})
    return rows, summary


# ----------------------------------------------------------------------- purity
def purity(rows: list[dict], n_units: int, n_windows: int) -> dict:
    """Does a label follow the unit or the moment?

    Only *active* windows count: a window where every unit is C carries no
    information about roles, and including such windows would make the
    'moment' look dominant for purely trivial reasons.
    """
    if not rows:
        return {}
    lab = np.array([x["role"] for x in rows]).reshape(n_windows, n_units)
    active = np.array([np.any(row != "C") for row in lab])
    if not active.any():
        return dict(unit_purity=0.0, time_purity=0.0, switches_per_unit=0.0,
                    active_window_fraction=0.0,
                    verdict="no window contains any non-C label (everything is quiet)")
    laba = lab[active]
    n_a = laba.shape[0]
    unit_pur = float(np.mean([
        np.max(np.unique(laba[:, i], return_counts=True)[1]) / n_a for i in range(n_units)
    ]))
    time_pur = float(np.mean([
        np.max(np.unique(laba[k], return_counts=True)[1]) / n_units for k in range(n_a)
    ]))
    switches = float(np.mean([np.sum(lab[1:, i] != lab[:-1, i]) for i in range(n_units)]))
    if time_pur - unit_pur > 0.10:
        verdict = "labels track the MOMENT (severity), not the unit"
    elif unit_pur - time_pur > 0.10:
        verdict = "labels track the UNIT"
    else:
        verdict = "mixed: neither the unit nor the moment dominates"
    return dict(unit_purity=round(unit_pur, 4), time_purity=round(time_pur, 4),
                switches_per_unit=round(switches, 3),
                active_window_fraction=round(float(active.mean()), 4), verdict=verdict)


# ------------------------------------------------------------------------ plots
def _font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def plot(rows: list[dict], summary: dict, pur: dict, out: Path) -> None:
    if Image is None or not rows:
        return
    W, H = 1500, 640
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f14, f12, f18 = _font(15), _font(12), _font(20)
    colors = {"P": (26, 110, 90), "C": (200, 140, 40), "L": (120, 60, 150)}
    INK = (25, 25, 25)

    # ---- left panel: (dp %, signed angle) trajectories
    pads = (80, 40, 40, 40)
    pw, ph = 760, H - 160
    xs = [r["dp_pct"] for r in rows]
    ys = [r["angle_signed_deg"] for r in rows]
    x0, x1 = min(xs + [-1]), max(xs + [1])
    y0, y1 = min(ys + [-0.5]), max(ys + [0.5])

    def sx(v):
        return int(pads[0] + (v - x0) / (x1 - x0 + 1e-9) * pw)

    def sy(v):
        return int(pads[1] + ph - (v - y0) / (y1 - y0 + 1e-9) * ph)

    d.rectangle([pads[0], pads[1], pads[0] + pw, pads[1] + ph], outline=(200, 200, 200))
    d.line([pads[0], sy(0), pads[0] + pw, sy(0)], fill=(210, 210, 210))
    d.line([sx(0), pads[1], sx(0), pads[1] + ph], fill=(210, 210, 210))

    units = sorted({r["unit"] for r in rows})
    for u in units:
        pts = [(r["window_end_s"], r) for r in rows if r["unit"] == u]
        pts.sort()
        for (t0, r0), (t1, r1) in zip(pts, pts[1:]):
            d.line([sx(r0["dp_pct"]), sy(r0["angle_signed_deg"]),
                    sx(r1["dp_pct"]), sy(r1["angle_signed_deg"])], fill=(225, 225, 225))
        last = max(pts, key=lambda pr: abs(pr[1]["score"]))[1]
        d.ellipse([sx(last["dp_pct"]) - 6, sy(last["angle_signed_deg"]) - 6,
                   sx(last["dp_pct"]) + 6, sy(last["angle_signed_deg"]) + 6],
                  fill=colors[last["role"]])
        d.text((sx(last["dp_pct"]) + 8, sy(last["angle_signed_deg"]) - 6), f"U{u}", fill=INK, font=f12)

    d.text((pads[0], 8), "signed power deviation vs signed angle excursion", fill=INK, font=f14)
    d.text((pads[0], H - 52), "power deviation (% of own base)", fill=INK, font=f12)
    d.text((6, pads[1] + 40), "signed", fill=INK, font=f12)
    d.text((6, pads[1] + 56), "angle (deg)", fill=INK, font=f12)
    lx = pads[0] + 8
    for role, name in (("P", "P support"), ("C", "C middle"), ("L", "L limited / hurting")):
        d.ellipse([lx, H - 30, lx + 12, H - 18], fill=colors[role])
        d.text((lx + 18, H - 32), name, fill=INK, font=f12)
        lx += 170

    # ---- right panel: purity bars
    rx, ry, rw = 980, 120, 420
    d.text((rx, 40), "who do the labels follow?", fill=INK, font=f14)
    bars = [("time purity", pur.get("time_purity", 0)), ("unit purity", pur.get("unit_purity", 0))]
    for j, (name, v) in enumerate(bars):
        top = ry + j * 150
        d.rectangle([rx, top, rx + rw, top + 60], outline=(180, 180, 180))
        d.rectangle([rx, top, rx + int(rw * v), top + 60], fill=(90, 140, 200))
        d.text((rx + 8, top + 20), f"{name}: {v:.2f}", fill=(255, 255, 255), font=f14)
    d.text((rx, ry + 300), f"windows with any non-C label: {pur.get('active_window_fraction', 0):.0%}",
           fill=INK, font=f12)
    d.text((rx, ry + 320), f"role counts: {summary.get('role_counts')}", fill=INK, font=f12)
    for j, line in enumerate(_wrap(pur.get("verdict", ""), 42)):
        d.text((rx, ry + 350 + j * 20), line, fill=INK, font=f12)
    d.text((rx, ry + 430), f"windows: {summary.get('windows')}   units: {summary.get('units')}", fill=INK, font=f12)

    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)


def _wrap(text: str, n: int) -> list[str]:
    return [text[i:i + n] for i in range(0, len(text), n)] or [""]


# ------------------------------------------------------------------------- demo
def demo() -> dict[str, np.ndarray]:
    """Six units, 60 windows: unit offsets + a slow common drift."""
    rng = np.random.default_rng(7)
    n_t, dt = 2800, 0.005
    t = np.arange(n_t) * dt
    units, base = 6, np.array([120.0, 150, 180, 90, 200, 110])
    offs = np.array([1.0, 0.6, 0.2, -0.4, -0.7, -1.0])
    sev = np.exp(-((t - 12.0) ** 2) / 0.8)
    power = np.zeros((n_t, units))
    theta = np.zeros((n_t, units))
    for i in range(units):
        resp = sev * offs[i] * base[i] * 0.03
        power[:, i] = base[i] + resp + rng.normal(0, base[i] * 0.001, n_t)
        theta[:, i] = np.deg2rad(2.0 * offs[i] * sev)
    freq = 60.0 - 0.06 * sev + rng.normal(0, 1e-4, n_t)
    freq = np.repeat(freq[:, None], units, axis=1)
    return dict(time=t, power=power, theta=theta, frequency=freq,
                active=np.ones((n_t, units), dtype=bool))


# ------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="append", default=[], type=Path,
                    help="case directory containing signals.npz (repeatable)")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--window", type=float, default=0.2)
    ap.add_argument("--stride", type=float, default=0.1)
    ap.add_argument("--event-time", type=float, default=10.0)
    ap.add_argument("--baseline-seconds", type=float, default=1.0)
    ap.add_argument("--f0", type=float, default=60.0)
    ap.add_argument("--tau", type=float, default=0.25)
    ap.add_argument("--w-power", type=float, default=0.6)
    ap.add_argument("--w-angle", type=float, default=0.4)
    args = ap.parse_args()

    runs = [("demo", demo())] if args.demo else [(p.name, load_run(p)) for p in args.run]
    if not runs:
        ap.error("pass --demo or at least one --run")

    all_rows, summaries = [], {}
    for name, data in runs:
        rows, summ = score_windows(data, args.window, args.stride, args.event_time,
                                   args.baseline_seconds, args.f0, args.tau,
                                   args.w_power, args.w_angle)
        n_windows = summ["windows"]
        pur = purity(rows, summ["units"], n_windows)
        for r in rows:
            r["case"] = name
        summ["purity"] = pur
        summaries[name] = summ
        all_rows.extend(rows)
        print(f"[{name}] windows={n_windows} units={summ['units']} "
              f"roles={summ['role_counts']} unit_pur={pur.get('unit_purity')} "
              f"time_pur={pur.get('time_purity')} -> {pur.get('verdict')}")

    args.out.mkdir(parents=True, exist_ok=True)
    cols = ["case", "window_end_s", "unit", "dp_pct", "angle_signed_deg",
            "power_support", "score", "rank", "headroom", "role"]
    with (args.out / "scores.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r[k] for k in cols})
    (args.out / "summary.json").write_text(json.dumps(summaries, indent=2))

    name, data = runs[0]
    rows = [r for r in all_rows if r["case"] == name]
    plot(rows, summaries[name], summaries[name]["purity"], args.out / "trajectories.png")
    print(f"wrote {args.out/'scores.csv'}, {args.out/'summary.json'}, {args.out/'trajectories.png'}")


if __name__ == "__main__":
    main()
