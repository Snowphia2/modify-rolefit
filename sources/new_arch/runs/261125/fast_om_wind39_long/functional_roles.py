"""Rank 300 MVA storage responses, with matched finite-energy comparisons."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.integrate import trapezoid

from report import OUT, load, operational_event, write_csv

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = OUT.parents[2]
DEST = RESULTS / "261126/fast_om_wind39_functional_roles"
BASELINE = RESULTS / "261125/fast_om_wind39_storage_rating/300mva/wind_only"
STUDIES = ("unlimited", "staged_reference", "wind_more_energy")
WINDOW_S, STRIDE_S = 30., 5.
ROLE_COLORS = {"P": "#137B68", "C": "#D2963F", "L": "#8862A3"}
ROUND_DECIMALS = 8


def window_rows(name: str, metadata: dict, trace: dict) -> list[dict]:
    time = trace["time"]
    initial = np.asarray(metadata["equilibrium_terminal_ref_mw"])
    buses = np.array(metadata["source_buses"])
    storage = np.flatnonzero(np.isin(buses, metadata["wind_buses"]))
    deviation = trace["theta"] - trace["theta"][0]
    rows = []
    for end in np.arange(WINDOW_S, time[-1]+1e-8, STRIDE_S):
        index = slice(np.searchsorted(time,end-WINDOW_S-1e-8), np.searchsorted(time,end+1e-8))
        t = time[index]
        active = trace["active"][index]
        online = active[-1]
        peers = active.all(axis=0)
        angle = np.rad2deg(deviation[index]-deviation[index][:, peers].mean(axis=1,keepdims=True))
        power = trace["power"][index]-initial
        span = t[-1]-t[0]
        score = trapezoid(angle*power,t,axis=0)/span
        mean_angle = trapezoid(angle,t,axis=0)/span
        mean_power = trapezoid(power,t,axis=0)/span
        standby = np.full(len(storage), np.nan)
        if metadata["usable_capacity_mwh"] is not None:
            standby = trace["soc"][index][-1]*np.asarray(metadata["usable_capacity_mwh"])
        rating = metadata["electrical_storage_nominal_mva"]
        mva = trace["apparent"][index][-1,storage]
        headroom = rating - mva
        ranked = sorted((int(slot) for slot in storage if peers[slot]),
                        key=lambda slot: (-round(float(score[slot]),ROUND_DECIMALS),buses[slot]))
        tied = len({round(float(score[slot]), ROUND_DECIMALS) for slot in ranked}) <= 1
        roles = {int(slot): "C" if tied else role
                 for role,third in zip(("P","C","L"),np.array_split(ranked,3),strict=True)
                 for slot in third}
        global_rank = {slot:i+1 for i,slot in enumerate(ranked)}
        for j,slot in enumerate(storage):
            role = roles.get(int(slot),"L")
            reason = "tied_scores" if tied else "score_tercile"
            if not online[slot]:
                reason = "energy_exit"
            elif not peers[slot]:
                reason = "not_online_for_window"
            elif headroom[j]<=1e-9:
                role,reason = "L","observed_rating_reached"
            elif role=="P":
                reason = "top_tercile_with_nominal_headroom"
            rows.append(dict(case=name,window_end_s=float(end),bus=int(buses[slot]),
                             online=bool(online[slot]),role=role,reason=reason,
                             score_mw_deg=float(score[slot]) if peers[slot] else None,
                             score_rank=global_rank.get(int(slot)),
                             mean_angle_deg=float(mean_angle[slot]) if peers[slot] else None,
                             mean_delta_mw=float(mean_power[slot]) if peers[slot] else None,
                             soc_remaining_mwh=float(standby[j]) if np.isfinite(standby[j]) else None,
                             nominal_apparent_headroom_mva=float(headroom[j]) if online[slot] else None))
    return rows


def visualize(out: Path, records: dict, rows: list[dict]) -> None:
    fig, axes = plt.subplots(3,1,figsize=(11.5,7.2),sharex=True,layout="constrained")
    for ax,name in zip(axes,STUDIES,strict=True):
        r,a=records[name]
        data=[row for row in rows if row["case"]==name]
        buses=[int(bus) for bus in r["source_buses"][2:]]
        y_index={bus:i for i,bus in enumerate(buses)}
        for role,color in ROLE_COLORS.items():
            section=[row for row in data if row["role"]==role and row["online"]]
            ax.scatter([r0["window_end_s"]/60 for r0 in section],[y_index[r0["bus"]] for r0 in section],
                       s=7,marker='s',color=color,linewidths=0)
        for i,t in enumerate(r["storage_exit_s"]):
            if t is not None:
                ax.hlines(i,t/60,a["time"][-1]/60,color="#283C53",linewidth=2.1)
                ax.scatter(t/60,i,marker='x',c="#283C53",s=32,zorder=5)
        for t in (2,6,10,17):
            ax.axvline(t,color="#9DAAB7",ls=":",lw=.9)
        ax.set_yticks(range(8),buses,fontsize=8)
        ax.set_ylabel("Storage bus")
        ax.set_title(name.replace("_"," "),loc="left",fontsize=10)
        ax.spines[["top","right"]].set_visible(False)
    from matplotlib.lines import Line2D
    legend=[Line2D([],[],marker="s",ls="",color=c,label=f"{role} rank") for role,c in ROLE_COLORS.items()]
    legend.append(Line2D([],[],marker="x",color="#283C53",label="SoC exit and offline"))
    fig.legend(handles=legend,loc="outside upper center",ncol=4,frameon=False)
    axes[-1].set_xlabel("Simulation time (min)")
    fig.savefig(out/"role_timeline.png",dpi=175)
    plt.close(fig)

    fig,axes=plt.subplots(3,1,figsize=(11,7),sharex=True,layout="constrained")
    for ax,name in zip(axes,STUDIES,strict=True):
        for bus in records[name][0]["source_buses"][2:]:
            series=[row for row in rows if row["case"]==name and row["bus"]==bus]
            ax.plot([row["window_end_s"]/60 for row in series],
                    [row["score_mw_deg"] if row["score_mw_deg"] is not None else np.nan for row in series],
                    label=f"Bus {bus}",lw=1.1)
        ax.axhline(0,color="#9DAAB7",lw=.75)
        ax.set_title(name.replace("_"," "),loc="left",fontsize=10)
        ax.set_ylabel("MW · deg")
        ax.spines[["top","right"]].set_visible(False)
    axes[0].legend(ncol=4,frameon=False,fontsize=8)
    axes[-1].set_xlabel("Simulation time (min)")
    fig.savefig(out/"continuous_scores.png",dpi=175)
    plt.close(fig)

    fig,axes=plt.subplots(2,1,figsize=(10,6.8),sharex=True,layout="constrained")
    for name,col in zip(STUDIES,("#1D746D","#AF6F3A","#76559A"),strict=True):
        _,a=records[name]
        time=a["time"]/60
        floor=np.where(a["active"],a["frequency"],np.inf).min(axis=1)
        axes[0].plot(time,floor,color=col,label=name.replace("_"," "))
        axes[1].step(time,a["active"][:,2:].sum(axis=1),where="post",color=col)
    axes[0].axhline(59.85,ls="--",c="#8F9BAB",lw=.8)
    axes[0].set_ylabel("Lowest online frequency (Hz)")
    axes[0].legend(frameon=False)
    axes[1].set(xlabel="Simulation time (min)",ylabel="Online storage units",ylim=(-.3,8.4))
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(out/"finite_soc_comparison.png",dpi=175)
    plt.close(fig)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=DEST)
    args=parser.parse_args()
    records={name:load(BASELINE if name=="unlimited" else args.out/name) for name in STUDIES}
    base, reference=records["unlimited"]
    rows,summary,exit_effects=[],[],[]
    for name,(metadata,trace) in records.items():
        assert metadata["electrical_storage_nominal_mva"]==300 and metadata["fixed_md"]
        assert metadata["last_integrated_s"]==1800. and metadata["failure"] is None
        np.testing.assert_allclose(trace["wind_command"],reference["wind_command"],atol=1e-7)
        np.testing.assert_allclose(metadata["baseline_M"],base["baseline_M"])
        np.testing.assert_allclose(metadata["baseline_D"],base["baseline_D"])
        exits=[t for t in metadata["storage_exit_s"] if t is not None]
        if exits:
            before=trace["time"]<min(exits)-1e-8
            for key in ("power","frequency","theta"):
                np.testing.assert_allclose(trace[key][before],reference[key][before],atol=1e-7,rtol=0)
            for bus,exit_s in zip(metadata["source_buses"][2:],metadata["storage_exit_s"],strict=True):
                if exit_s is None:
                    continue
                t=trace["time"]
                after=(t>=exit_s+20)&(t<=exit_s+25)
                prior=(t>=exit_s-5)&(t<exit_s)
                slot=metadata["source_buses"].index(bus)
                assert not trace["active"][after,slot].any()
                other = [i for i in range(2,10) if i!=slot]
                exit_effects.append(dict(case=name,bus=bus,exit_s=exit_s,
                    removed_vs_unlimited_mw=float(reference["power"][after,slot].mean()),
                    departing_pre_event_mw=float(trace["power"][prior,slot].mean()),
                    change_other_storage_mw=float(trace["power"][after][:,other].sum(axis=1).mean()
                        -trace["power"][prior][:,other].sum(axis=1).mean()),
                    change_sg_mw=float(trace["power"][after,:2].sum(axis=1).mean()
                        -trace["power"][prior,:2].sum(axis=1).mean()),
                    delta_other_storage_mw=float((trace["power"][after,2:].sum(axis=1)
                        -reference["power"][after,2:].sum(axis=1)+reference["power"][after,slot]).mean()),
                    delta_sg_mw=float((trace["power"][after,:2]-reference["power"][after,:2]).sum(axis=1).mean())))
        group=window_rows(name,metadata,trace)
        rows.extend(group)
        when,_=operational_event(metadata,trace,.15)
        summary.append(dict(case=name,n_role_records=len(group),storage_exits=len(exits),
                            first_soc_exit_s=min(exits) if exits else None,
                            min_online_frequency_hz=float(np.where(trace["active"],trace["frequency"],np.inf).min()),
                            first_0p15_hz_breach_s=when,first_slip_s=metadata["first_slip_s"],
                            final_online=int(trace["active"][-1,2:].sum()),
                            peak_storage_mva=max(metadata["storage_peak_mva"])))
    write_csv(args.out/"functional_roles.csv",rows)
    write_csv(args.out/"scenario_summary.csv",summary)
    if exit_effects:
        write_csv(args.out/"soc_exit_effects.csv",exit_effects)
    visualize(args.out,records,rows)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
