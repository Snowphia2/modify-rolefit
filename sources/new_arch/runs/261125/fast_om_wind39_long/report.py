"""Compare long-horizon handoffs and cluster GRID39-Y8 power-angle traces."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import networkx as nx
import numpy as np
from matplotlib.lines import Line2D
from scipy.spatial.distance import cdist

from role_scene_clusters import COLORS, fit_centers, silhouette, write_csv
from simulate import CASES, OUT
from vsg_bench.wind39 import Wind39Circuit

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CALIBRATION = ("wind_east", "wind_west", "wind_mild")
WINDOWS = (5, 30)
LEVELS = np.array([.02, .1])


def load(path: Path) -> tuple[dict, dict]:
    result = json.loads((path/'result.json').read_text())
    with np.load(path/'signals.npz') as raw:
        return result, {k: raw[k] for k in raw.files}


def milestones(result: dict) -> list[tuple[str, float, int]]:
    spec = result['scenario']
    marks = []
    if spec['wind']:
        marks.extend([('wind_ramp_start', 120., spec['ramp_bus']), ('wind_ramp_end',360.,spec['ramp_bus']),
                      ('wind_drop_1',600.,spec['first_bus']), ('wind_drop_2',1020.,spec['second_bus'])])
    marks.extend(('soc_exhausted', instant, result['source_buses'][slot+2])
                 for slot, instant in enumerate(result['storage_exit_s']) if instant is not None)
    return sorted(marks, key=lambda item: item[1])


def first_held(mask, t, secs):
    indices = np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
    for lo, hi in zip(indices[::2],indices[1::2],strict=True):
        if t[hi-1]-t[lo]>=secs-1e-8:
            return float(t[lo])
    return None


def operational_event(r: dict, a: dict, frequency_band: float) -> tuple[float | None, str]:
    t = a['time']
    low, high = np.min(np.where(a['active'],a['frequency'],np.inf),axis=1), np.max(
        np.where(a['active'],a['frequency'],-np.inf),axis=1)
    flags = [(first_held((low<60-frequency_band)|(high>60+frequency_band),t,5.),'frequency_band'),
             (first_held((a['voltage'].min(axis=1)<.90)|(a['voltage'].max(axis=1)>1.10),t,5.),'voltage_band'),
             (r['first_slip_s'],'pole_slip')]
    reached = [(time,reason) for time,reason in flags if time is not None]
    return min(reached) if reached else (None,'numerical_stop' if r['failure'] else 'right_censored')


def handoffs(r: dict, a: dict) -> list[dict]:
    t = a['time']
    rows = []
    marks = milestones(r)
    for index,(kind,event,bus) in enumerate(marks):
        pre = (t>=event-5)&(t<event)
        next_event = marks[index+1][1] if index+1<len(marks) else t[-1]+1
        end = min(event+(240 if kind=='wind_ramp_start' else 30),next_event-.2,t[-1])
        post=(t>=event)&(t<=end)
        if not pre.any() or not post.any():
            continue
        times=t[post]
        pre_p=a['power'][pre].mean(axis=0)
        pickup=a['power'][post]-pre_p
        online=a['active'][post]
        wind_difference=a['wind_power'][post].sum(axis=1)-a['wind_power'][pre].sum(axis=1).mean()
        for slot,source_bus in enumerate(r['source_buses']):
            began=first_held((pickup[:,slot]>=1.) & online[:,slot],times,2.)
            tail=times>=max(event,end-5.)
            rows.append(dict(case=r['scenario']['name'],event=kind,event_min=event/60,event_bus=bus,
                             source_bus=source_bus,source_kind='SG' if slot<2 else 'storage_VSG',
                             delay_s=round(began-event,3) if began is not None else None,
                             end_delta_mw=float(pickup[tail,slot].mean()),
                             realized_wind_delta_mw=float(wind_difference[tail].mean()),
                             observed_to_min=end/60))
    return rows


def event_power_balance(records: dict, pickup: list[dict], c: Wind39Circuit) -> list[dict]:
    bins: dict[tuple, list[dict]] = {}
    for row in pickup:
        key = (row['case'], row['event'], row['event_min'], row['event_bus'])
        bins.setdefault(key, []).append(row)
    result = []
    for (case, event, minutes, bus), rows in bins.items():
        _, a = records[case]
        t = a['time']
        start, end = minutes*60, rows[0]['observed_to_min']*60
        pre = (t>=start-5)&(t<start-1e-8)
        tail = (t>=max(start,end-5)-1e-8)&(t<=end+1e-8)
        demand = (a['voltage']**2 @ c.load_g) * c.base / 1e6
        demand_delta = demand[tail].mean()-demand[pre].mean()
        wind = rows[0]['realized_wind_delta_mw']
        sg = sum(row['end_delta_mw'] for row in rows if row['source_kind']=='SG')
        storage = sum(row['end_delta_mw'] for row in rows if row['source_kind']=='storage_VSG')
        eligible = [row for row in rows if row['delay_s'] is not None]
        quickest = min((row['delay_s'] for row in eligible), default=None)
        first = ' '.join(str(row['source_bus']) for row in eligible if row['delay_s']==quickest)
        result.append(dict(case=case,event=event,event_min=minutes,event_bus=bus,
                           first_source_buses=first,first_pickup_s=quickest,wind_delta_mw=wind,
                           sg_delta_mw=sg,storage_delta_mw=storage,bus_demand_delta_mw=demand_delta,
                           remainder_network_dissipation_delta_mw=wind+sg+storage-demand_delta))
    return result


def power_angle(a: dict, r: dict, width: int) -> tuple[np.ndarray,np.ndarray,np.ndarray,np.ndarray]:
    t=a['time']
    stride = {1: .2, 5: 1., 30: 5.}[width]
    t_end = np.arange(float(width), t[-1]+1e-7, stride).round(8)
    raw=np.full((len(t_end),10,2),np.nan)
    angle=a['theta']-a['theta'][0]
    reference=np.array(r['equilibrium_terminal_ref_mw'])
    for i,end in enumerate(t_end):
        index=slice(np.searchsorted(t,end-width-1e-8),np.searchsorted(t,end+1e-8))
        online=a['active'][index].all(axis=0)
        phase=angle[index][:,online]
        peer=phase-phase.mean(axis=1,keepdims=True)
        raw[i,online,0]=(a['power'][index][:,online].mean(axis=0)-reference[online])/reference[online]
        raw[i,online,1]=np.rad2deg(np.ptp(peer,axis=0))
    return t_end,raw,np.isfinite(raw[...,0]),a['active'][np.searchsorted(t,t_end-1e-8)]


def learn(features: dict, calibration: tuple[str, ...] = CALIBRATION) -> tuple[np.ndarray,np.ndarray,dict,dict]:
    z={key: np.arcsinh(x[1]/LEVELS) for key,x in features.items()}
    bank=np.concatenate([z[key][::4][np.isfinite(z[key][::4,:,0])] for key in calibration])
    mu,sd=bank.mean(axis=0),bank.std(axis=0)
    bank=(bank-mu)/sd
    held=np.concatenate([val[::24][np.isfinite(val[::24,:,0])] for key,val in z.items() if key not in calibration])
    held=(held-mu)/sd
    centers={k:fit_centers(bank,k) for k in (2,3,4)}
    score={k:silhouette(held,cdist(held,cent).argmin(axis=1)) for k,cent in centers.items()}
    return mu,sd,centers,score


def plot_topology(out,case, width,r,a,t,labels, network, layout, *, sample_seconds=None):
    marks=milestones(r)
    counts=np.array([np.bincount(row[row>=0],minlength=3) for row in labels])
    top=np.flatnonzero(counts.min(axis=1)>=2)
    if not top.size:
        top=np.flatnonzero(counts.min(axis=1)>0)
    balanced= float(t[top[len(top)//2]]) if len(top) else 1030.
    exits=[ev[1] for ev in marks if ev[0]=='soc_exhausted']
    first_exit = exits[0]+width+5 if exits else 1200.
    later_exit = exits[-1]+width+5 if exits else 1500.
    candidates=(sample_seconds if sample_seconds is not None else
                [60.,360.,610.,1030.,balanced,first_exit,later_exit,t[-1],1200.,1500.])
    chosen=[]
    for instant in candidates:
        i=int(np.argmin(np.abs(t-instant)))
        if i not in chosen:
            chosen.append(i)
        if len(chosen)==8:
            break
    columns = 3 if len(chosen)==6 else 4
    fig,axes=plt.subplots(2,columns,figsize=(13.7 if columns==3 else 15.5,7.7),layout='constrained')
    for ax,j in zip(axes.flat,sorted(chosen),strict=False):
        ax.set_axis_off()
        nx.draw_networkx_edges(network,layout,ax=ax,width=.8,edge_color='#BCC8D1')
        nx.draw_networkx_nodes(network,layout,ax=ax,node_size=59,node_color='#EDF0F3')
        affected=sorted({bus for kind,when,bus in marks if kind.startswith('wind') and t[j]>=when})
        if affected:
            nx.draw_networkx_nodes(network,layout,ax=ax,nodelist=affected,node_size=215,node_color='none',
                                   node_shape='s',edgecolors='#233A50',linewidths=1.)
        nx.draw_networkx_nodes(network,layout,ax=ax,nodelist=r['source_buses'],node_size=153,
            node_color=[COLORS[g] if g>=0 else '#9EA7AF' for g in labels[j]],edgecolors='white',linewidths=.7)
        nx.draw_networkx_labels(network,layout,ax=ax,font_size=7,font_color='#18283B')
        inactive=[node for node,label in zip(r['source_buses'],labels[j],strict=True) if label<0]
        if inactive:
            nx.draw_networkx_nodes(network,layout,ax=ax,nodelist=inactive,node_size=195,node_color='none',
                                   edgecolors='#596A78',linewidths=1.2)
        sizes=' / '.join(map(str,counts[j]))
        elapsed = f'{int(t[j]//60):02d}:{t[j]%60:04.1f}' if width==1 or sample_seconds is not None else f'{t[j]/60:.2f} min'
        ax.set_title(f'{elapsed}  ·  P0 / P1 / P2: {sizes}',fontsize=11,color='#243A4D')
    for ax in list(axes.flat)[len(chosen):]:
        ax.set_axis_off()
    fig.suptitle(f'GRID39-Y8  ·  {case.replace("_"," ")}  ·  {width} s windows',fontsize=15,color='#243A4D')
    handles=[Line2D([],[],linestyle='none',marker='o',color=col,label=f'P{i}',markersize=8)
             for i,col in enumerate(COLORS)]
    if np.any(labels[chosen]<0):
        handles.append(Line2D([],[],linestyle='none',marker='o',color='#9EA7AF',
                              label='Unavailable in window',markersize=8))
    handles.append(Line2D([],[],linestyle='none',marker='s',markerfacecolor='none',color='#233A50',label='Affected wind bus'))
    fig.legend(handles=handles,loc='outside lower center',ncol=len(handles),frameon=False,fontsize=9)
    fig.savefig(out/f'{case}_topology_{width}s.png',dpi=150)
    plt.close(fig)


def survival_plot(out, all_runs, summaries):
    fig,axes=plt.subplots(2,1,figsize=(10,7),layout='constrained')
    lookup={row['case']:row for row in summaries}
    palette=['#236979','#B06A30','#805993','#73915B','#BA625E','#4375AA','#8F7956']
    profiles=[(r,a) for r,a in all_runs.values() if r['scenario']['wind'] and r['scenario']['scale'] is not None]
    for (r,a),color in zip(profiles,palette,strict=True):
        key=r['scenario']['name']
        axes[0].step(a['time']/60,a['active'][:,2:].sum(axis=1)/8,where='post',color=color,label=key.replace('_',' '))
    t=all_runs['staged_reference'][1]['time']/60
    for key, group in [('wind + finite SoC',profiles),('control profiles',[v for v in all_runs.values()
                         if not (v[0]['scenario']['wind'] and v[0]['scenario']['scale'] is not None)])]:
        if any(r['failure'] is not None for r,_ in group):
            continue
        for field, limit, style in [('limit_breach_min', .50, '-'), ('tight_breach_min', .15, '--')]:
            endpoint=np.array([lookup[r['scenario']['name']][field] or np.inf for r,_ in group])
            axes[1].step(t,(t[:,None]<endpoint).mean(axis=1),where='post',linestyle=style,
                         label=f'{key}, ±{limit:.2f} Hz (n={len(group)})')
    for ax in axes:
        for event in (2,6,10,17):
            ax.axvline(event,linestyle=':',color='#A4AFBA',linewidth=.95)
        ax.set_ylim(-.03,1.05)
        ax.grid(axis='y',alpha=.25)
        ax.legend(frameon=False,ncol=3,fontsize=9,loc='lower left')
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_title('Storage remaining online',loc='left')
    axes[1].set_title('Fraction of tested profiles without threshold failure',loc='left')
    axes[1].set_xlabel('Simulation time (min)')
    fig.savefig(out/'survival_curves.png',dpi=165)
    plt.close(fig)


def timeline_plot(out: Path, result: dict, data: dict) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10, 8.1), sharex=True, layout='constrained')
    t = data['time']/60
    axes[0].plot(t, data['wind_power'].sum(axis=1)-data['wind_power'][0].sum(), color='#27717E', label='Wind total')
    for selection, label, color in ((slice(0, 2),'Synchronous machines','#8C5B9E'),
                                     (slice(2, None),'Storage VSGs','#BB7241')):
        p = data['power'][:,selection].sum(axis=1)
        axes[0].plot(t, p-p[0], color=color, label=label)
    low = np.min(np.where(data['active'],data['frequency'],np.inf),axis=1)
    high = np.max(np.where(data['active'],data['frequency'],-np.inf),axis=1)
    axes[1].fill_between(t,low,high,color='#68B8B0',alpha=.45)
    axes[1].plot(t,low,color='#27717E',linewidth=.95)
    axes[1].axhline(59.85,color='#996044',linestyle='--',linewidth=.8,label='59.85 Hz threshold')
    axes[1].legend(frameon=False,loc='lower left',fontsize=8)
    for i,bus in enumerate(result['source_buses'][2:]):
        axes[2].plot(t,100*data['soc'][:,i],label=f'Bus {bus}',linewidth=1.2)
    for ax,title,unit in zip(axes,('Power transfer', 'Frequency envelope of online sources','Storage usable SoC'),
                             ('Change (MW)','Hz','%'),strict=True):
        ax.set_title(title,loc='left',fontsize=11)
        ax.set_ylabel(unit)
        ax.spines[['top','right']].set_visible(False)
        for kind, time, _ in milestones(result):
            ax.axvline(time/60,linewidth=.7,color='#A2ADB7',linestyle=':' if kind=='soc_exhausted' else '--')
    axes[0].legend(frameon=False,ncol=3,loc='upper left')
    axes[2].legend(frameon=False,ncol=4,loc='upper right',fontsize=8)
    axes[2].set_xlabel('Simulation time (min)')
    fig.savefig(out/'staged_reference_timeline.png',dpi=165)
    plt.close(fig)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    out=parser.parse_args().out
    records={case.name:load(out/case.name) for case in CASES}
    table,pickup=[],[]
    for case,(r,a) in records.items():
        when, reason=operational_event(r,a,.50)
        tight, tight_reason=operational_event(r,a,.15)
        exits=[e for e in r['storage_exit_s'] if e is not None]
        table.append(dict(case=case,minutes=r['last_integrated_s']/60,
                          storage_exits=len(exits),first_storage_exit_min=min(exits)/60 if exits else None,
                          min_hz=np.where(a['active'],a['frequency'],np.inf).min(),
                          voltage_min_pu=a['voltage'].min(),voltage_max_pu=a['voltage'].max(),
                          storage_max_mva=max(r['storage_peak_mva']),
                          limit_breach_min=when/60 if when is not None else None,
                          tight_breach_min=tight/60 if tight is not None else None,
                          outcome=reason,tight_outcome=tight_reason,numerical_failure=r['failure']))
        pickup.extend(handoffs(r,a))
    write_csv(out/'scenario_summary.csv',table)
    write_csv(out/'handoffs.csv',pickup)
    circuit=Wind39Circuit()
    write_csv(out/'event_power_balance.csv',event_power_balance(records,pickup,circuit))
    network=nx.Graph()
    network.add_nodes_from(range(1,40))
    network.add_edges_from((int(row[0]),int(row[1])) for row in circuit.case.branch if row[10])
    layout=nx.spring_layout(network,seed=39)
    assigned,groups,model,figures=[],[],{},[]
    for width in WINDOWS:
        outputs={case:power_angle(a,r,width) for case,(r,a) in records.items()}
        mu,sd,centers,scores=learn(outputs)
        model[width]=dict(centers_physical=(np.sinh(centers[3]*sd+mu)*LEVELS).tolist(),silhouette=scores,
                          standardized_centers=centers[3].tolist(),center=mu.tolist(),scale=sd.tolist())
        for case,(t,raw,online,active) in outputs.items():
            labels=np.full(raw.shape[:2],-1,dtype=int)
            labels[online]=cdist((np.arcsinh(raw[online]/LEVELS)-mu)/sd,centers[3]).argmin(axis=1)
            counts=np.array([np.bincount(row[row>=0],minlength=3) for row in labels])
            r,a=records[case]
            reference = r['equilibrium_terminal_ref_mw']
            groups.append(dict(case=case,window_s=width,n_windows=len(t),
                               windows_three=int((counts.min(axis=1)>0).sum()),
                               windows_three_two_each=int((counts.min(axis=1)>=2).sum()),
                               after_drop2_three=int(((t>1020)&(counts.min(axis=1)>0)).sum()),
                               after_drop2_three_two_each=int(((t>1020)&(counts.min(axis=1)>=2)).sum())))
            for i,instant in enumerate(t):
                for slot,source in enumerate(r['source_buses']):
                    assigned.append(dict(case=case,window_s=width,end_s=instant,bus=source,
                                         source_kind='SG' if slot<2 else 'storage_VSG',active=active[i,slot],
                                         group=f'P{labels[i,slot]}' if online[i,slot] else '',
                                         mean_delta_power_mw=raw[i,slot,0]*reference[slot] if online[i,slot] else '',
                                         mean_delta_power_fraction=raw[i,slot,0] if online[i,slot] else '',
                                         angle_swing_deg=raw[i,slot,1] if online[i,slot] else ''))
            if width==30 or case in ('staged_reference','wind_severe','wind_early_energy','wind_only'):
                plot_topology(out,case,width,r,a,t,labels,network,layout)
                figures.append(f'| {case} | {width} | [拓扑快照]({case}_topology_{width}s.png) |')
    write_csv(out/'window_roles.csv',assigned)
    write_csv(out/'cluster_summary.csv',groups)
    (out/'models.json').write_text(json.dumps(model,indent=2)+'\n')
    (out/'figures.md').write_text('# GRID39-Y8 多时点分类拓扑图\n\n| 工况 | 窗口（秒） | 图 |\n| --- | ---: | --- |\n'+'\n'.join(figures)+'\n')
    survival_plot(out,records,table)
    timeline_plot(out,*records['staged_reference'])


if __name__=='__main__':
    main()
