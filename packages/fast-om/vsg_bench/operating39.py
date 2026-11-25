"""Periodic synchronized operating point of the original exported39 circuit.

All original EMF magnitudes, setpoints and droop parameters stay fixed. The
common frequency is an unknown because this model has no infinite slack grid.
This is not a standard MATPOWER39 substitution or a rated-frequency guarantee.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from scipy.optimize import root
from openmodelica_vsg.marl.plant import OMEGA_BASE,PHASE_SHIFTS,SOURCE_AMPLITUDE
from openmodelica_vsg.marl.fault_plant import FaultPlant

ROOT=Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class PeriodicPoint39:
    theta: np.ndarray
    delta_omega: float
    state_phasor: np.ndarray
    input_phasor: np.ndarray
    output_phasor: np.ndarray
    power_w: np.ndarray
    swing_residual_w: np.ndarray
    electrical_residual: float
    matrix_sha256: str
    manifest_sha256: str

    def __post_init__(self):
        for name in ('theta','state_phasor','input_phasor','output_phasor','power_w','swing_residual_w'):
            value=np.array(getattr(self,name),copy=True)
            value.flags.writeable=False
            object.__setattr__(self,name,value)

    @property
    def frequency_hz(self):return 60+self.delta_omega/(2*np.pi)

    def metadata(self):
        return dict(initialization='periodic_original39_common_frequency_droop_balance',
            buses=39,agents=10,electrical_states=len(self.state_phasor),frequency_hz=self.frequency_hz,
            theta_rad=self.theta.tolist(),generation_power_mw=(self.power_w/1e6).tolist(),
            absorbing_source_slots=np.flatnonzero(self.power_w<0).tolist(),
            maximum_swing_residual_w=float(abs(self.swing_residual_w).max()),
            electrical_relative_residual=self.electrical_residual,
            matrix_sha256=self.matrix_sha256,manifest_sha256=self.manifest_sha256,
            scope='algebraic_periodic_candidate_requires_dynamic_and_native_initialization_gates',
            exclusions=['rated_frequency_60Hz_guarantee','source_capacity_SOC_feasibility','standard_IEEE39_equivalence'])


def read_circuit(directory: Path | None=None):
    directory=directory or ROOT/'openmodelica_vsg/build/marl_fault'
    path=directory/'manifest.json';manifest=json.loads(path.read_text())
    for name,expected in manifest['source_sha256'].items():
        source=ROOT/'openmodelica_vsg/modelica/VSG39'/name
        if hashlib.sha256(source.read_bytes()).hexdigest()!=expected:raise ValueError('Original39 source and exported matrices differ')
    matrix=directory/manifest['scenarios']['0']['file']
    sha=hashlib.sha256(matrix.read_bytes()).hexdigest()
    if sha!=manifest['scenarios']['0']['sha256']:raise ValueError('Original39 matrix digest differs')
    with np.load(matrix) as saved:data={k:saved[k].copy() for k in saved.files}
    if any(np.any(data[k]) for k in ('x0','u0')):raise ValueError('Periodic candidate currently requires zero affine offsets')
    return manifest,data,sha,hashlib.sha256(path.read_bytes()).hexdigest()


def solve_periodic_point(directory: Path | None=None) -> PeriodicPoint39:
    manifest,data,matrix_sha,manifest_sha=read_circuit(directory)
    a,b,c,d=(data[key] for key in ('A','B','C','D'))
    names=data['output_names'].tolist()
    current=np.array([names.index(f'sourceCurrent[{j}]') for j in range(1,31)])
    voltage=np.array([names.index(f'sourceNodeVoltage[{j}]') for j in range(1,31)])
    pset=np.asarray(manifest['pset_w']);droop=np.asarray(manifest['baseline_D'])
    eye=np.eye(len(a))
    def physical(z):
        theta=np.r_[0.,z[:9]];omega=OMEGA_BASE+z[9]
        u=(SOURCE_AMPLITUDE*np.exp(1j*(theta[:,None]+PHASE_SHIFTS))).ravel()
        x=solve(1j*omega*eye-a,b@u)
        y=c@x+d@u
        power=.5*np.real(y[current].reshape(10,3)*np.conj(y[voltage].reshape(10,3))).sum(1)
        return theta,u,x,y,power
    def mismatch(z):return (physical(z)[-1]-pset+droop*z[9]*1e9)/1e9
    solution=root(mismatch,np.zeros(10),tol=1e-10)
    if not solution.success or not np.isfinite(solution.x).all() or abs(mismatch(solution.x)).max()>1e-9:
        raise RuntimeError('Original39 periodic droop balance could not be solved')
    theta,u,x,y,power=physical(solution.x);w=float(solution.x[9])
    residual=float(np.max(abs(1j*(OMEGA_BASE+w)*x-a@x-b@u))/max(1.,np.max(abs(b@u))))
    if residual>1e-10:raise ValueError('Periodic electrical derivative balance failed')
    return PeriodicPoint39(theta,w,x,u,y,power,power-pset+droop*w*1e9,residual,matrix_sha,manifest_sha)


class PeriodicFaultPlant39(FaultPlant):
    def __init__(self,n_envs: int,h: float=.0001,dt: float=.01,fault_on: float=10.):
        self.periodic_point=solve_periodic_point()
        super().__init__(n_envs,h=h,dt=dt,fault_on=fault_on)

    def reset(self,indices=None,durations=None):
        super().reset(indices,durations)
        ids=np.arange(self.n_envs) if indices is None else np.asarray(indices,dtype=int)
        self.x[ids]=self.periodic_point.state_phasor.imag
        self.theta[ids]=self.periodic_point.theta
        self.delta_omega[ids]=self.periodic_point.delta_omega
        self.ref_theta[ids]=self.theta[ids]
        return self.observe()
