"""Size-independent balanced operating-point solver for new benchmark maps.

PV/Q limits, thermal ratings and transient feasibility are distinct gates.
This solver provides an unconstrained balanced PQ/PV power-flow operating point.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import root
from .cases import PowerFlowCase


@dataclass(frozen=True)
class OperatingPoint:
    voltage_pu: np.ndarray
    bus_generation_mva: np.ndarray
    residual_pu: float
    base_mva: float

    def __post_init__(self):
        for name in ('voltage_pu','bus_generation_mva'):
            a=np.array(getattr(self,name),dtype=complex,copy=True)
            a.flags.writeable=False
            object.__setattr__(self,name,a)

    def metadata(self) -> dict:
        return dict(base_mva=self.base_mva,residual_pu=self.residual_pu,
                    minimum_voltage_pu=float(abs(self.voltage_pu).min()),
                    maximum_voltage_pu=float(abs(self.voltage_pu).max()),
                    total_generation_mw=float(self.bus_generation_mva.real.sum()),
                    scope='balanced_PQ_PV_unconstrained_no_thermal_Q_limit_or_dynamic_feasibility_claim')


def admittance(case: PowerFlowCase) -> np.ndarray:
    n=len(case.bus)
    y=np.zeros((n,n),complex)
    for branch in case.branch:
        if branch[10] == 0:
            continue
        f,t=branch[:2].astype(int)-1
        z=complex(branch[2],branch[3])
        if abs(z)==0:
            raise ValueError('Zero-impedance branch needs an explicit bus-merge model')
        tap=(branch[8] or 1.)*np.exp(1j*np.deg2rad(branch[9]))
        series=1/z
        shunt=.5j*branch[4]
        y[f,f]+=(series+shunt)/abs(tap)**2
        y[t,t]+=series+shunt
        y[f,t]-=series/np.conj(tap)
        y[t,f]-=series/tap
    y[np.diag_indices(n)]+=(case.bus[:,4]+1j*case.bus[:,5])/case.base_mva
    return y


def solve_operating_point(case: PowerFlowCase) -> OperatingPoint:
    bus,gen=case.bus,case.gen
    n=len(bus)
    if np.count_nonzero(bus[:,1]==3)!=1:
        raise ValueError('Operating-point solver requires one slack source per connected map')
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    branches=case.branch[case.branch[:,10]!=0]
    nodes=branches[:,:2].astype(int)-1
    graph=csr_matrix((np.ones(2*len(nodes)),(np.r_[nodes[:,0],nodes[:,1]],np.r_[nodes[:,1],nodes[:,0]])),shape=(n,n))
    if connected_components(graph,directed=False)[0]!=1:
        raise ValueError('Disconnected maps need explicit per-island operating points')
    y=admittance(case)
    specified=-(bus[:,2]+1j*bus[:,3])/case.base_mva
    angles=np.deg2rad(bus[:,8]).copy()
    magnitudes=bus[:,7].copy()
    generating=gen[gen[:,7]!=0]
    for node in np.flatnonzero(np.isin(bus[:,1],(2,3))):
        if not np.any(generating[:,0]==node+1):
            raise ValueError('PV/slack bus has no active voltage-setting source')
    for source in generating:
        node=int(source[0])-1
        specified[node]+=complex(source[1],source[2])/case.base_mva
        if bus[node,1] in (2,3):
            sources=generating[generating[:,0]==node+1]
            if np.ptp(sources[:,5])>1e-10:
                raise ValueError('Sources at one PV bus request inconsistent voltage setpoints')
            magnitudes[node]=source[5]
    non_slack=np.flatnonzero(bus[:,1]!=3)
    pq=np.flatnonzero(bus[:,1]==1)
    def unpack(x):
        a,m=angles.copy(),magnitudes.copy()
        a[non_slack]=x[:len(non_slack)]
        m[pq]=x[len(non_slack):]
        return m*np.exp(1j*a)
    def mismatch(x):
        v=unpack(x)
        difference=v*np.conj(y@v)-specified
        return np.r_[difference.real[non_slack],difference.imag[pq]]
    solution=root(mismatch,np.r_[angles[non_slack],magnitudes[pq]],tol=1e-10)
    residual=float(np.max(np.abs(mismatch(solution.x))))
    voltage=unpack(solution.x)
    if not solution.success or residual>1e-8 or not np.isfinite(voltage).all() or abs(voltage).min()<1e-6:
        raise RuntimeError(f'Power flow failed: {solution.message}; residual={residual}')
    generation=voltage*np.conj(y@voltage)*case.base_mva+(bus[:,2]+1j*bus[:,3])
    # Numerical roundoff on load-only buses is not a physical generator.
    occupied=np.isin(bus[:,0],generating[:,0])
    if np.max(np.abs(generation[~occupied]),initial=0.)>case.base_mva*1e-8:
        raise RuntimeError('Unmodeled bus generation remains in the operating point')
    generation[~occupied]=0.
    return OperatingPoint(voltage,generation,residual,case.base_mva)
