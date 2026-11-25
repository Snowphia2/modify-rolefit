"""MATPOWER power flow and a three-phase RLC descriptor circuit.

Bus quantities are referred to 22 kV. This is a change of units, retaining
per-unit branch impedances and transformer taps. Positive-sequence data is
extended with independent grounded phases, explicitly assuming Z0=Z1.
Loads are constant impedances matched to the solved operating point.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.optimize import root
from scipy.sparse import csr_matrix, diags, kron

ROOT = Path(__file__).resolve().parent
OMEGA = 120 * np.pi
BASE = 100e6
VREF = 22000.
ZREF = VREF**2 / BASE
PHASES = np.array([0., -2*np.pi/3, 2*np.pi/3])


def dump(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def load_case() -> dict:
    text = (ROOT/'data/case118.m').read_text()
    result = {}
    for key in ('bus', 'gen', 'branch'):
        body = re.search(rf'mpc\.{key}\s*=\s*\[(.*?)\];', text, re.S).group(1)
        rows = [line.split('%')[0].strip().rstrip(';') for line in body.splitlines()]
        result[key] = np.array([list(map(float, line.split())) for line in rows if line])
    assert result['bus'].shape[0] == 118 and result['gen'].shape[0] == 54
    assert result['branch'].shape[0] == 186
    assert np.all(result['branch'][:, 9] == 0), 'Nonzero phase-shifting taps require a different EMT extension'
    assert np.all(result['branch'][:, 10] == 1) and np.all(result['gen'][:, 7] == 1)
    return result


def solve_power_flow(case: dict) -> tuple[np.ndarray, np.ndarray, float]:
    bus, gen, branch = (case[key] for key in ('bus', 'gen', 'branch'))
    y = np.zeros((118, 118), complex)
    for row in branch:
        f, t = row[:2].astype(int) - 1
        tap = row[8] or 1.
        series = 1/complex(row[2], row[3]); shunt = .5j*row[4]
        y[f, f] += (series+shunt)/tap**2; y[t, t] += series+shunt
        y[f, t] -= series/tap; y[t, f] -= series/tap
    y[np.diag_indices(118)] += (bus[:, 4]+1j*bus[:, 5])/100
    spec = -(bus[:, 2]+1j*bus[:, 3])/100
    for row in gen: spec[int(row[0])-1] += complex(row[1], row[2])/100
    non_slack = np.flatnonzero(bus[:, 1] != 3); pq = np.flatnonzero(bus[:, 1] == 1)
    angles = np.deg2rad(bus[:, 8]); magnitudes = bus[:, 7].copy()
    for row in gen: magnitudes[int(row[0])-1] = row[5]

    def unpack(x):
        a = angles.copy(); m = magnitudes.copy()
        a[non_slack] = x[:len(non_slack)]; m[pq] = x[len(non_slack):]
        return m*np.exp(1j*a)

    def mismatch(x):
        v = unpack(x); difference = v*np.conj(y@v)-spec
        return np.r_[difference.real[non_slack], difference.imag[pq]]

    solution = root(mismatch, np.r_[angles[non_slack], magnitudes[pq]], tol=1e-10)
    residual = float(np.max(np.abs(mismatch(solution.x))))
    if not solution.success or residual > 1e-8: raise RuntimeError(f'Power flow failed: {solution.message}, {residual}')
    voltage = unpack(solution.x)
    injection = voltage*np.conj(y@voltage)+(bus[:, 2]+1j*bus[:, 3])/100
    return voltage, injection[gen[:, 0].astype(int)-1], residual


class Circuit:
    """E dx/dt = K x + B u, ordered by bus, line, source, shunt currents."""

    def __init__(self, fault_buses: tuple[int, ...] = (69,)):
        if len(fault_buses) not in (1, 2) or len(set(fault_buses)) != len(fault_buses) or any(b < 1 or b > 118 for b in fault_buses):
            raise ValueError('One or two distinct fault buses are supported')
        self.fault_buses = fault_buses
        self.case = load_case()
        bus, gen, branch = (self.case[key] for key in ('bus', 'gen', 'branch'))
        self.v0, self.sgen, self.pf_residual = solve_power_flow(self.case)
        self.gen_buses = gen[:, 0].astype(int)-1; self.ng = len(gen)
        self.pset_w = self.sgen.real*BASE
        self.baseline_M = np.full(self.ng, .02); self.baseline_D = np.full(self.ng, .2)
        rgen = .01/ZREF; xgen = OMEGA*.001/ZREF
        igen = np.conj(self.sgen/self.v0[self.gen_buses])
        self.emf = self.v0[self.gen_buses]+complex(rgen, xgen)*igen
        # Match MATPOWER P/Q at the solved Vm, without changing its demand.
        self.load_g = bus[:, 2]/100/np.abs(self.v0)**2 + bus[:, 4]/100
        inductive = bus[:, 3]/100/np.abs(self.v0)**2 + np.maximum(-bus[:, 5], 0)/100
        capacitive = np.maximum(bus[:, 5], 0)/100
        self.shunt_buses = np.flatnonzero(inductive > 0)
        self.nl = len(branch); self.nsh = len(self.shunt_buses)
        n = 118+self.nl+self.ng+self.nsh
        e = np.zeros(n); k = np.zeros((n, n)); b = np.zeros((n, self.ng))
        k[np.arange(118), np.arange(118)] = -self.load_g
        e[:118] = capacitive/OMEGA
        initial = np.zeros(n, complex); initial[:118] = self.v0
        for j, row in enumerate(branch):
            f, t = row[:2].astype(int)-1; tap = row[8] or 1.; index = 118+j
            e[index] = row[3]/OMEGA; k[index, index] = -row[2]
            k[index, f] = 1/tap; k[index, t] = -1
            k[f, index] = -1/tap; k[t, index] = 1
            e[f] += row[4]/(2*OMEGA*tap**2); e[t] += row[4]/(2*OMEGA)
            initial[index] = (self.v0[f]/tap-self.v0[t])/complex(row[2], row[3])
        self.gen_index = np.arange(118+self.nl, 118+self.nl+self.ng)
        for j, (node, index) in enumerate(zip(self.gen_buses, self.gen_index)):
            e[index] = xgen/OMEGA; k[index, index] = -rgen
            k[index, node] = -1; k[node, index] = 1; b[index, j] = 1
            initial[index] = igen[j]
        for j, node in enumerate(self.shunt_buses):
            index = 118+self.nl+self.ng+j
            e[index] = 1/(OMEGA*inductive[node]); k[index, node] = 1; k[node, index] = -1
            initial[index] = -1j*inductive[node]*self.v0[node]
        self.e = np.repeat(e, 3)
        self.k = kron(csr_matrix(k), csr_matrix(np.eye(3)), format='csc')
        self.b = kron(csr_matrix(b), csr_matrix(np.eye(3)), format='csc')
        self.initial = (initial[:, None]*np.exp(1j*PHASES)).reshape(-1)
        self.emf_abc = (self.emf[:, None]*np.exp(1j*PHASES)).reshape(-1)
        self.nx = len(self.e)
        residual = self.matrix((0,)*len(fault_buses))@self.initial - 1j*OMEGA*self.e*self.initial + self.b@self.emf_abc
        self.steady_residual = float(np.max(np.abs(residual)))
        # Open-contact snubbers give a minute stationary error, recorded in manifest.
        if self.steady_residual > 1e-4: raise RuntimeError(f'EMT initialization residual {self.steady_residual}')

    def matrix(self, masks: tuple[int, ...]):
        result = self.k.copy().tolil()
        for node, mask in zip(self.fault_buses, masks):
            # Resistances copied from the 39-bus three-phase breaker, in ohms.
            g = ZREF*np.array([1e-6+(1000 if mask & (1 << p) else 0) for p in range(3)])
            rg = .01/ZREF
            fault = np.diag(g)-rg*np.outer(g, g)/(1+rg*g.sum())
            indices = np.arange((node-1)*3, node*3)
            for p in range(3):
                for q in range(3): result[indices[p], indices[q]] -= fault[p, q]
        return result.tocsc()

    def manifest(self):
        return dict(bus_count=118, branch_count=self.nl, agents=self.ng, electrical_coordinates=self.nx,
                    differential_states=int(np.count_nonzero(self.e)),fault_buses=self.fault_buses,
                    case_source='https://github.com/MATPOWER/matpower/blob/master/data/case118.m',
                    case_sha256=hashlib.sha256((ROOT/'data/case118.m').read_bytes()).hexdigest(),
                    pf_residual_pu=self.pf_residual,emt_steady_residual_pu=self.steady_residual,
                    generator_buses=(self.gen_buses+1).tolist(),pset_mw=(self.pset_w/1e6).tolist(),
                    baseline_M=self.baseline_M.tolist(),baseline_D=self.baseline_D.tolist(),
                    controller_base_w=1e9,network_base_va=BASE,referred_voltage_v=VREF,
                    assumptions=['all 54 generator/PV buses are VSGs, including synchronous condensers',
                                 'constant impedance demands matched at solved power-flow voltages',
                                 'independent grounded phase extension Z0=Z1; no original zero-sequence data',
                                 'existing source R=0.01 ohm, L=0.001 H on 22kV referred side',
                                 'uniform source component defaults M=0.02,D=0.2; not canonical IEEE118 dynamic data',
                                 'power-flow steady electrical and controller initialization; no zero-state energization'])
