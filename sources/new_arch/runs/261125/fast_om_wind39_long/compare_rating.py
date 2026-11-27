"""Matched 30/300 MVA comparison and signed-angle export."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from report import OUT, event_power_balance, handoffs, load, operational_event, write_csv
from role_power_angle_screen import angle_window
from vsg_bench.wind39 import Wind39Circuit

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEST = OUT.parent.parent / "fast_om_wind39_storage_rating"
CASES = ("wind_mild", "wind_only")
RATINGS = (30, 300)


def visual(out: Path, case: str, traces: dict) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.4), sharex=True, layout="constrained")
    for rating, color in zip(RATINGS, ('#235D75', '#AE6E37'), strict=True):
        _, a = traces[rating]
        times = a['time'] / 60
        f = a['frequency']
        p = a['power']
        axes[0].plot(times, f.min(axis=1), color=color, label=f'{rating} MVA per storage VSG')
        axes[1].plot(times, (p[:, 2:]-p[0, 2:]).sum(axis=1), color=color)
        theta = a['theta'] - a['theta'][0]
        axes[2].plot(times, np.rad2deg(np.ptp(theta, axis=1)), color=color)
    axes[0].axhline(59.85, color='#8B9299', linestyle=':', linewidth=.9, label='59.85 Hz comparison band')
    axes[0].legend(frameon=False, loc='lower left', fontsize=8)
    for ax, title, unit in zip(axes, ('Minimum source frequency', 'Storage contribution above initial output',
                                     'Spread of source-angle displacement'), ('Hz', 'MW', 'deg'), strict=True):
        for time in (2, 6, 10, 17):
            ax.axvline(time, color='#A0ADB7', linestyle='--', linewidth=.7)
        ax.set_title(title, loc='left', fontsize=11, color='#243A4D')
        ax.set_ylabel(unit)
        ax.spines[['top','right']].set_visible(False)
    axes[2].set_xlabel('Simulation time (min)')
    fig.suptitle(f'GRID39-Y8  ·  {case.replace("_", " ")}  ·  Fixed nominal M/D', color='#243A4D')
    fig.savefig(out/f'{case}_rating_comparison.png', dpi=165)
    plt.close(fig)


def summarize(out: Path) -> None:
    c = Wind39Circuit()
    steady, balance, features = [], [], []
    for case in CASES:
        traces = {rating: load(OUT/case if (rating, case)==(30,'wind_only') else out/f'{rating}mva'/case)
                  for rating in RATINGS}
        r30, a30 = traces[30]
        r300, a300 = traces[300]
        assert r30['scenario']==r300['scenario'] and r30['step_s']==r300['step_s']
        for key in ('time', 'wind_command'):
            np.testing.assert_allclose(a30[key], a300[key], atol=1e-7, rtol=0.)
        for key in ('power', 'voltage', 'frequency'):
            np.testing.assert_allclose(a30[key][0], a300[key][0], atol=1e-6, rtol=0.)
        np.testing.assert_allclose(r300['baseline_M'][2:],np.array(r30['baseline_M'][2:])*10)
        np.testing.assert_allclose(r300['baseline_D'][2:],np.array(r30['baseline_D'][2:])*10)
        for rating,(r,a) in traces.items():
            assert r['last_integrated_s']==1800. and not r['failure'] and a['active'].all()
            t=a['time']
            breach, _ = operational_event(r,a,.15)
            for label, on, off in (('ramp',120,600),('drop_1',600,1020),('drop_2',1020,1800)):
                select=(t>=on)&(t<=off)
                pre=np.flatnonzero(t<on)[-1]
                post=(t>=off-5)&(t<off)
                freq=a['frequency']
                angle=a['theta'][select]-a['theta'][pre]
                steady.append(dict(case=case,storage_mva=rating,event=label,
                                   nadir_hz=float(freq[select].min()),end_freq_hz=float(freq[post].mean()),
                                   max_angle_spread_deg=float(np.rad2deg(np.ptp(angle,axis=1)).max()),
                                   min_voltage_pu=float(a['voltage'][select].min()),
                                   peak_storage_device_mva=float(a['apparent'][select,2:].max()),
                                   first_f_outside_0p15_s=breach, first_slip_s=r['first_slip_s']))
            records = event_power_balance({case:(r,a)},handoffs(r,a),c)
            balance.extend(dict(storage_mva=rating,**row) for row in records)
            shift = a['theta'] - a['theta'][0]
            relative = np.rad2deg(shift - shift.mean(axis=1, keepdims=True))
            for instant in np.arange(30., t[-1]+1e-7, 5.):
                selected = (t>=instant-30.-1e-8)&(t<=instant+1e-8)
                means, changes, swings = angle_window(relative[selected], t[selected])
                for bus, mean, change, swing in zip(r['source_buses'],means,changes,swings,strict=True):
                    features.append(dict(case=case,storage_mva=rating,time_s=instant,bus=bus,
                                         mean_relative_angle_deg=mean,relative_angle_change_deg=change,
                                         angle_swing_deg=swing))
        visual(out,case,traces)
    write_csv(out/'electrical_metrics.csv',steady)
    write_csv(out/'power_balance.csv',balance)
    write_csv(out/'signed_angle_windows.csv',features)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DEST)
    summarize(p.parse_args().out)
