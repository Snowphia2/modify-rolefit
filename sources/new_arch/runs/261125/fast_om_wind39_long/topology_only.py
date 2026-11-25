"""Classify the wind-event windows that precede any storage depletion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.spatial.distance import cdist

from report import LEVELS, OUT, learn, load, plot_topology, power_angle, write_csv
from vsg_bench.wind39 import Wind39Circuit

SCENARIOS = ("wind_only", "wind_east", "wind_west", "wind_mild", "wind_severe")
CALIBRATION = ("wind_east", "wind_west", "wind_severe")
EVENTS = (120., 360., 600., 1020.)
SNAPSHOTS = {30: (490., 610., 730., 850., 970., 1030.), 1: (482., 602., 722., 842., 962., 1022.)}


def select(data, result, width):
    t, raw, online, active = power_angle(data, result, width)
    first_exit = min((s for s in result["storage_exit_s"] if s is not None), default=np.inf)
    valid = (t < first_exit) & np.any((t[:, None] >= np.array(EVENTS)-5.)
                                     & (t[:, None] <= np.array(EVENTS)+35.), axis=1)
    return t[valid], raw[valid], online[valid], active[valid]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out / "topology_only"
    out.mkdir(exist_ok=True)
    minute_out = args.out / "topology_minutes"
    minute_out.mkdir(exist_ok=True)
    records = {name: load(args.out/name) for name in SCENARIOS}
    c = Wind39Circuit()
    g = nx.Graph()
    g.add_nodes_from(range(1, 40))
    g.add_edges_from((int(row[0]), int(row[1])) for row in c.case.branch if row[10])
    layout = nx.spring_layout(g, seed=39)
    totals, samples, figures, model, series, snapshots = [], [], [], {}, [], []
    for width in (1, 5, 30):
        features = {name: select(data, result, width) for name,(result,data) in records.items()}
        mu, sd, centers, scores = learn(features, CALIBRATION)
        model[width] = dict(calibration=CALIBRATION, centers_physical=(np.sinh(centers[3]*sd+mu)*LEVELS).tolist(),
                            center=mu.tolist(), scale=sd.tolist(), standardized_centers=centers[3].tolist(),
                            holdout_silhouette=scores)
        for name,(t,raw,_,_) in features.items():
            d = (np.arcsinh(raw.reshape(-1,2)/LEVELS)-mu)/sd
            labels = cdist(d,centers[3]).argmin(axis=1).reshape(-1,10)
            counts = np.array([np.bincount(row,minlength=3) for row in labels])
            if width==30 or (width==1 and name=='wind_mild'):
                meta,data=records[name]
                ends,values,online,_ = power_angle(data, meta, width)
                indices = np.searchsorted(ends, SNAPSHOTS[width])
                assert np.array_equal(ends[indices], SNAPSHOTS[width]) and online[indices].all()
                x=(np.arcsinh(values[indices].reshape(-1,2)/LEVELS)-mu)/sd
                markers=cdist(x,centers[3]).argmin(axis=1).reshape(-1,10)
                plot_topology(minute_out,name,width,meta,data,ends[indices],markers,g,layout,
                              sample_seconds=SNAPSHOTS[width])
                for instant, row in zip(ends[indices],markers,strict=True):
                    snapshots.append(dict(case=name,window_s=width,end_s=instant,
                                      **{f'P{i}_buses': ' '.join(str(bus) for bus,label in zip(meta['source_buses'],row,
                                         strict=True) if label==i) for i in range(3)}))
                series.append(f'| {name} | {width} | [六张快照]({name}_topology_{width}s.png) |')
            for j, instant in enumerate(t):
                for slot, source in enumerate(records[name][0]["source_buses"]):
                    samples.append(dict(case=name,window_s=width,end_s=instant,bus=source,group=f"P{labels[j,slot]}",
                                        local_delta_power_fraction=raw[j,slot,0],angle_swing_deg=raw[j,slot,1]))
            for event, instant in (("ramp_start",120.),("ramp_end",360.),("drop1",600.),("drop2",1020.)):
                keep = (t>=instant)&(t<=instant+35)
                windows = counts[keep]
                triple = (windows.min(axis=1)>0)
                balanced = (windows.min(axis=1)>=2)
                best = None
                if triple.any():
                    block = np.flatnonzero(keep)[triple]
                    best = int(block[np.argmax(counts[block].min(axis=1))])
                totals.append(dict(case=name,window_s=width,event=event,n_windows=len(windows),
                                   n_three=int(triple.sum()),n_three_two_each=int(balanced.sum()),
                                   example_end_s=t[best] if best is not None else '',
                                   example_counts='/'.join(map(str,counts[best])) if best is not None else ''))
                if event not in ('drop1','drop2') or (width==30 and name!='wind_mild'):
                    continue
                offsets = (-5, 0, 5, 10, 15, 20, 25, 35) if width==30 else (-2, 0, .4, 1, 2, 5, 12, 25)
                default = [instant+offset for offset in offsets]
                chosen = list(dict.fromkeys((t[best],*default)))[:8] if best is not None else default
                demo = f'{name}_{event}'
                meta,data=records[name]
                plot_topology(out,demo,width,meta,data,t,labels,g,layout,sample_seconds=chosen)
                figures.append(f'| {name} | {event} | {width} | [拓扑图]({demo}_topology_{width}s.png) |')
    write_csv(out/"wind_event_cluster_counts.csv",totals)
    write_csv(out/"wind_event_roles.csv",samples)
    (out/"event_models.json").write_text(json.dumps(model,indent=2)+'\n')
    (out/"figures.md").write_text("# 风电扰动且储能未退出的拓扑\n\n"
                                  "| 工况 | 掉出力事件 | 窗口（秒） | 拓扑 |\n| --- | --- | ---: | --- |\n"
                                  +"\n".join(figures)+"\n")
    write_csv(minute_out/'snapshot_groups.csv',snapshots)
    (minute_out/'figures.md').write_text('# GRID39-Y8 分钟级贡献响应拓扑\n\n'
                                        '| 工况 | 窗口（秒） | 拓扑序列 |\n| --- | ---: | --- |\n'
                                        +'\n'.join(series)+'\n')


if __name__ == "__main__":
    main()
