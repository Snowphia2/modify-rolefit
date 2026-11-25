"""Offline complete33-map arrays and algebraic voltage projections for EnvPool.

Runtime C++ support is verified separately from this offline export. The exported projection
preserves every inductor coordinate, including the zero-shunt external bus KCL.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu
from .envpool_backend import archive
from .grid33 import Plant33


def projection(plant: Plant33, mask: int) -> tuple[np.ndarray,np.ndarray]:
    c=plant.circuit; n=3*c.nb
    k=plant._solver(mask,plant.h)[0]
    a=k[:n,:n].toarray()
    vi=k[:n,n:].toarray(); iv=k[n:,:n].toarray(); ii=k[n:,n:]; bi=c.b[n:]
    bare=np.flatnonzero(np.max(abs(a),axis=1)<1e-20)
    derivative=vi[bare]/c.e[n:][None]
    a[bare]=derivative@iv
    current=-vi.copy(); source=np.zeros((n,3*c.ng),complex)
    current[bare]=-derivative@ii
    source[bare]=-derivative@bi
    solver=splu(csc_matrix(a))
    return solver.solve(current),solver.solve(source)


def export33(plant: Plant33,path: Path) -> None:
    c=plant.circuit
    fault=plant.faults[0] if plant.faults else None
    nonfault=plant.power_events+plant.switch_events
    times=sorted({t for e in nonfault for t in (e.on_s,e.off_s) if t is not None})
    arrays=dict(integration_s=[plant.h],decision_s=[plant.dt],
        fault_on=[fault.on_s if fault else 10.],fault_duration=[fault.off_s-fault.on_s if fault else 0.],kind=[33],ng=[c.ng],nb=[c.nb],nx=[c.nx],e=c.e,initial=c.initial,emf=c.emf,
        gen_buses=c.gen_buses,gen_index=c.gen_index,pset=c.pset_w,
        baseline_M=c.baseline_M,baseline_D=c.baseline_D,control_indices=c.control_indices,
        external_indices=c.external_indices,base_w=[c.base],vref=[c.vref],zref=[c.zref],
        fault_buses=[fault.target] if fault else [1],
        phase_resistance=[fault.phase_resistance_ohm if fault else .001],
        ground_resistance=[fault.ground_resistance_ohm if fault else .01],
        contact_open_resistance=[c.open_r],stage_times=times)
    def sparse(matrix,prefix):
        m=matrix.tocsc()
        arrays.update({prefix+'shape':m.shape,prefix+'data':m.data,
                       prefix+'indices':m.indices,prefix+'indptr':m.indptr})
    sparse(c.b,'b_')
    plant.reset()
    # Stage0 is the unswitched matrix, including events whose on time is0.
    c.k=plant.base_k.copy();plant.pset_w=c.pset_w.copy();plant.active_events.clear();plant._cache.clear()
    for stage,instant in enumerate([None,*times]):
        if instant is not None:
            plant.time[:]=instant
            plant._events()
        arrays[f'stage{stage}_pset']=plant.pset_w.copy()
        arrays[f'stage{stage}_operating']=plant.operating_mask().astype(float)
        for mask in range(8):
            k=plant._solver(mask,plant.h)[0]
            prefix=f'k{stage*8+mask}_'
            sparse(k,prefix)
            current,source=projection(plant,mask)
            arrays[prefix+'project_current']=current
            arrays[prefix+'project_source']=source
            n=3*c.nb
            a=k[:n,:n].toarray();vi=k[:n,n:].toarray()
            iv=k[n:,:n].toarray();ii=k[n:,n:];bi=c.b[n:]
            bare=np.flatnonzero(np.max(abs(a),axis=1)<1e-20)
            derivative=vi[bare]/c.e[n:][None]
            a[bare]=derivative@iv
            sparse(csc_matrix(a),prefix+'project_a_')
            sparse(ii,prefix+'project_ii_');sparse(bi,prefix+'project_bi_')
            arrays[prefix+'project_vi']=vi
            arrays[prefix+'project_bare']=bare
            arrays[prefix+'project_derivative']=derivative
    archive(path,arrays)
    plant.reset()
