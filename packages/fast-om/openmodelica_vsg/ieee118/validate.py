"""Numerical/native gates that must qualify the source before IEEE118 training."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import evaluate
from .native import simulate
from .network import ROOT, dump


def fingerprints():
    paths = list(ROOT.glob('*.py'))+list((ROOT/'modelica').glob('*.mo'))+[ROOT/'data/case118.m']
    return {str(path.relative_to(ROOT.parent)):hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(paths)}


def compare_arrays(coarse, reference):
    t = coarse['time']; f = coarse['frequency']; theta = coarse['theta']
    rf = np.stack([np.interp(t, reference['time'], reference['frequency'][:, j]) for j in range(f.shape[1])], axis=1)
    relative = theta-theta[:, :1]; rtheta = reference['theta']-reference['theta'][:, :1]
    rt = np.stack([np.interp(t, reference['time'], rtheta[:, j]) for j in range(f.shape[1])], axis=1)
    return dict(max_frequency_error_hz=float(np.max(np.abs(f-rf))),
                max_relative_angle_error_deg=float(np.max(np.abs(relative-rt))*180/np.pi))


def validate(folder: Path, fault_buses=(69,), durations=(0., .5, .9), coarse_dir=None, fine_dir=None, native_dir=None):
    results = {}
    for h in (.001, .0001):
        source = (coarse_dir if h == .001 else fine_dir)
        if source is None:
            results[h] = evaluate(None, folder/f'h{h}', durations, h, fault_buses, label='baseline')
        else:
            report = json.loads((source/'baseline.json').read_text())
            if report['h_s'] != h or report['fault_buses'] != list(fault_buses): raise ValueError('Cached baseline setup differs')
            by_duration = {row['duration_s']:row for row in report['scenarios']}
            results[h] = dict(scenarios=[by_duration[d] for d in durations])
    checks = []
    for duration, coarse_end, fine_end in zip(durations, results[.001]['scenarios'], results[.0001]['scenarios']):
        with np.load((coarse_dir or folder/'h0.001')/f'baseline_duration{duration:.4f}.npz') as data: coarse = dict(data)
        with np.load((fine_dir or folder/'h0.0001')/f'baseline_duration{duration:.4f}.npz') as data: fine = dict(data)
        # Exclude samples past either first slip from precision comparison.
        limit = min(coarse_end['slip_s'] or 30., fine_end['slip_s'] or 30.)
        coarse = {k:v[coarse['time'] < limit-.02] for k, v in coarse.items()}
        metrics = compare_arrays(coarse, fine)
        opening = np.asarray(coarse_end['actual_open_s'])-np.asarray(fine_end['actual_open_s'])
        metrics['opening_error_s'] = float(np.abs(opening).max())
        metrics['same_outcome'] = coarse_end['success'] == fine_end['success']
        metrics['gate_pass'] = metrics['max_frequency_error_hz'] < .01 and metrics['max_relative_angle_error_deg'] < 1. and metrics['opening_error_s'] <= .0003+1e-8 and metrics['same_outcome']
        checks.append(dict(duration_s=duration,kind='coarse_vs_full_100us',**metrics))
        native_folder = folder/f'native_{duration:.4f}'
        native_horizon = 2. if duration == 0 else 30. if fine_end['slip_s'] is None else min(30., fine_end['slip_s']+1.)
        if native_dir is None:
            csv = simulate(duration, native_folder, native_horizon)
        else:
            csv = native_dir/f'native_{duration:.4f}'/'native.csv'
            native_record = json.loads((csv.parent/'request.json').read_text())
            if native_record['duration_s'] != duration or native_record['horizon_s'] < native_horizon:
                raise ValueError('Cached native scenario differs')
            current = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'modelica').glob('*.mo')}
            if current != native_record['source_hashes']: raise ValueError('Native sources differ')
        frame = pd.read_csv(csv).drop_duplicates('time', keep='last')
        native = dict(time=frame['time'].to_numpy(),
                      frequency=np.stack([frame[f'frequency[{j}]'].to_numpy() for j in range(1,55)],axis=1),
                      theta=np.stack([frame[f'theta[{j}]'].to_numpy() for j in range(1,55)],axis=1))
        fine_short = {k:v[(fine['time'] < limit-.02)&(fine['time'] <= native['time'][-1])] for k, v in fine.items()}
        metrics = compare_arrays(fine_short, native)
        native_open = [float(frame[f'fault{j+1}.actualOpenTime[{p+1}]'].iloc[-1]) for j in range(len(fault_buses)) for p in range(3)]
        metrics['opening_error_s'] = float(np.max(np.abs(np.asarray(native_open)-fine_end['actual_open_s'])))
        disp = native['theta']-native['theta'][:1]
        native_slip = bool(np.any(np.ptp(disp, axis=1) >= 2*np.pi))
        metrics['same_slip_outcome'] = native_slip == (fine_end['slip_s'] is not None)
        metrics['gate_pass'] = metrics['max_frequency_error_hz'] < .01 and metrics['max_relative_angle_error_deg'] < 1. and metrics['opening_error_s'] <= .0003+1e-8 and metrics['same_slip_outcome']
        checks.append(dict(duration_s=duration,kind='full_100us_vs_native',**metrics))
    report = dict(gate_pass=all(c['gate_pass'] for c in checks),h_s=.001,fault_buses=list(fault_buses),
                  source_hashes=fingerprints(),checks=checks,
                  scope='Fixed power-flow initial state; baseline controls; compared until before first pole slip')
    dump(folder/'gate.json', report); print(report, flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--output',type=Path,default=ROOT/'results/validation')
    parser.add_argument('--fault-buses',type=int,nargs='+',default=[69]); parser.add_argument('--durations',type=float,nargs='+',default=[0.,.5,.9])
    parser.add_argument('--coarse-dir',type=Path); parser.add_argument('--fine-dir',type=Path);parser.add_argument('--native-dir',type=Path)
    args = parser.parse_args(); report = validate(args.output,args.fault_buses,args.durations,args.coarse_dir,args.fine_dir,args.native_dir)
    if not report['gate_pass']: raise SystemExit('IEEE118 numerical precision gate failed')
