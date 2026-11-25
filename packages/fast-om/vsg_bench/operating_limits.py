"""Explicit operating-point limits and PV-to-PQ reactive-limit preparation.

The audit uses MATPOWER P/Q, voltage and branch ratings. Generator mBase is
a controller base, so this module never infers an apparent-power rating from it.
Single-device source buses are required to avoid inventing power allocation.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from .cases import PowerFlowCase
from .power_flow import OperatingPoint, solve_operating_point


def _sources(case: PowerFlowCase) -> np.ndarray:
    ids=np.flatnonzero(case.gen[:,7]!=0)
    if len(set(case.gen[ids,0]))!=len(ids):
        raise ValueError('Device limit audit requires explicit allocation for co-located generators')
    if np.any(case.gen[ids,4]>case.gen[ids,3]) or np.any(case.gen[ids,9]>case.gen[ids,8]) or np.any(case.bus[:,12]>case.bus[:,11]):
        raise ValueError('Declared operating limits are reversed')
    return ids


def clip_voltage_setpoints_to_bus_limits(case: PowerFlowCase) -> tuple[PowerFlowCase,tuple[dict,...]]:
    """Prepare a new case with voltage-source setpoints inside stated bus bounds."""
    gen=case.gen.copy();changes=[]
    for index in _sources(case):
        node=int(gen[index,0])-1
        if case.bus[node,1] not in (2,3):continue
        old=float(gen[index,5]);new=float(np.clip(old,case.bus[node,12],case.bus[node,11]))
        if new!=old:
            gen[index,5]=new;changes.append(dict(generator_index=int(index),bus=node+1,
                old_voltage_setpoint_pu=old,new_voltage_setpoint_pu=new))
    return replace(case,gen=gen),tuple(changes)


def audit_operating_limits(case: PowerFlowCase,point: OperatingPoint,tolerance: float=1e-6) -> dict:
    if not np.isfinite(tolerance) or tolerance<0:raise ValueError('Finite nonnegative limit tolerance required')
    ids=_sources(case);v=point.voltage_pu
    if len(v)!=len(case.bus) or point.base_mva!=case.base_mva:raise ValueError('Operating point does not match case dimensions/base')
    devices=[];violations=[]
    for index in ids:
        row=case.gen[index];bus=int(row[0]);power=point.bus_generation_mva[bus-1]
        record=dict(generator_index=int(index),bus=bus,p_mw=float(power.real),q_mvar=float(power.imag),
            p_min_mw=float(row[9]),p_max_mw=float(row[8]),q_min_mvar=float(row[4]),q_max_mvar=float(row[3]))
        devices.append(record)
        for name,value,lower,upper in [('p_mw',power.real,row[9],row[8]),('q_mvar',power.imag,row[4],row[3])]:
            if value<lower-tolerance or value>upper+tolerance:
                violations.append(dict(kind='generator_'+name,generator_index=int(index),bus=bus,value=float(value),lower=float(lower),upper=float(upper)))
    for index,row in enumerate(case.bus):
        magnitude=float(abs(v[index]))
        if magnitude<row[12]-tolerance or magnitude>row[11]+tolerance:
            violations.append(dict(kind='bus_voltage_pu',bus=index+1,value=magnitude,lower=float(row[12]),upper=float(row[11])))
    branches=[];unrated=[]
    for index,row in enumerate(case.branch):
        if not row[10]:continue
        f,t=row[:2].astype(int)-1;tap=(row[8] or 1.)*np.exp(1j*np.deg2rad(row[9]));series=1/complex(row[2],row[3]);shunt=.5j*row[4]
        current_f=(series+shunt)/abs(tap)**2*v[f]-series/np.conj(tap)*v[t]
        current_t=(series+shunt)*v[t]-series/tap*v[f]
        s_f=v[f]*np.conj(current_f)*case.base_mva;s_t=v[t]*np.conj(current_t)*case.base_mva
        record=dict(branch=index+1,from_bus=int(f+1),to_bus=int(t+1),from_mva=float(abs(s_f)),to_mva=float(abs(s_t)),
            from_mw=float(s_f.real),to_mw=float(s_t.real),rate_a_mva=float(row[5]))
        branches.append(record)
        if row[5]<=0:unrated.append(index+1)
        elif max(abs(s_f),abs(s_t))>row[5]+tolerance:
            violations.append(dict(kind='branch_rate_a_mva',branch=index+1,value=float(max(abs(s_f),abs(s_t))),upper=float(row[5])))
    return dict(declared_limits_passed=not violations,violations=violations,generators=devices,branches=branches,
        branches_without_declared_rate_a=unrated,apparent_generator_ratings_verified=False,
        scope='initial_balanced_P_Q_voltage_declared_branch_rate_a_audit_not_dynamic_or_device_capability_curve')


@dataclass(frozen=True)
class ReactiveLimitedPoint:
    case: PowerFlowCase
    point: OperatingPoint
    conversions: tuple[dict,...]


def solve_reactive_limited_point(case: PowerFlowCase,tolerance_mvar: float=1e-6) -> ReactiveLimitedPoint:
    """Clamp violated PV-source Q, then resolve as PQ. Slack limits are audited.

    An active-set source remains PQ once clamped. This is a declared initial
    preparation policy, without an optimal dispatch or voltage-control claim.
    Input tables remain immutable and original voltage/P setpoints are retained.
    """
    if not np.isfinite(tolerance_mvar) or tolerance_mvar<0:raise ValueError('Finite nonnegative reactive tolerance required')
    ids=_sources(case);bus=case.bus.copy();gen=case.gen.copy();conversions=[]
    for _ in range(len(ids)+1):
        candidate=replace(case,bus=bus,gen=gen);point=solve_operating_point(candidate);changed=False
        for index in ids:
            node=int(gen[index,0])-1
            if bus[node,1]!=2:continue
            actual=float(point.bus_generation_mva[node].imag);lower,upper=gen[index,4],gen[index,3]
            if lower>upper:raise ValueError('Generator reactive limits are reversed')
            if actual<lower-tolerance_mvar or actual>upper+tolerance_mvar:
                bound=float(np.clip(actual,lower,upper));bus[node,1]=1;gen[index,2]=bound;changed=True
                conversions.append(dict(generator_index=int(index),bus=node+1,unconstrained_q_mvar=actual,
                    fixed_q_mvar=bound,rule='violated_PV_to_PQ_no_release'))
        if not changed:return ReactiveLimitedPoint(candidate,point,tuple(conversions))
    raise RuntimeError('Reactive-limit preparation exhausted its finite PV active set')
