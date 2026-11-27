"""Minute-scale GRID39-Y8 phasor experiment with finite storage energy."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.optimize import root

from vsg_bench.mixed39 import OMEGA
from vsg_bench.wind39 import Wind39Circuit

OUT = Path(__file__).resolve().parents[3] / "results/261125/fast_om_wind39_long/refined"
ETA = .95
BASE_CAPACITY = (5., 6.2, 7.5, 8.5, 10., 11., 12., 14.)


@dataclass(frozen=True)
class Scenario:
    name: str
    ramp_bus: int = 30
    first_bus: int = 32
    second_bus: int = 35
    ramp_drop: float = 40.
    first_drop: float = 75.
    second_drop: float = 120.
    scale: float | None = 1.
    rotate: int = 0
    wind: bool = True


PRIMARY = Scenario("staged_reference")
CASES = (
    Scenario("normal_unlimited", scale=None, wind=False),
    Scenario("soc_only", wind=False),
    Scenario("wind_only", scale=None),
    replace(PRIMARY, name="wind_early_energy", scale=.78),
    PRIMARY,
    replace(PRIMARY, name="wind_more_energy", scale=1.3),
    replace(PRIMARY, name="wind_east", ramp_bus=36, first_bus=37, second_bus=35, rotate=2),
    replace(PRIMARY, name="wind_west", ramp_bus=30, first_bus=31, second_bus=32, rotate=4),
    replace(PRIMARY, name="wind_severe", ramp_drop=70., first_drop=125., second_drop=220.),
    replace(PRIMARY, name="wind_mild", ramp_drop=25., first_drop=45., second_drop=70., rotate=1),
)


class Meters(NamedTuple):
    power_mw: np.ndarray
    apparent_mva: np.ndarray
    voltage_pu: np.ndarray
    wind_mw: np.ndarray


class Phasor:
    def __init__(self, c: Wind39Circuit):
        self.c = c
        self.matrix = -c.k.toarray()[::3, ::3] + 1j * OMEGA * np.diag(c.e[::3])
        self.excitation = c.b.toarray()[::3, ::3].astype(complex)
        self.wind_drive = np.eye(len(self.matrix), dtype=complex)[:, c.wind_buses]
        self.wind_voltage = c.v0[c.wind_buses].copy()
        self.base_mva = c.base / 1e6
        self.wind_q = c.wind_power_mva.imag
        self.amp_limit = 1.2 * c.wind_rated_mva
        self.emf_mag = abs(c.emf)
        self.active = np.ones(c.ng, bool)
        self.configure()

    def configure(self) -> None:
        matrix, excitation = self.matrix.copy(), self.excitation.copy()
        for slot in np.flatnonzero(~self.active):
            index = self.c.gen_index[slot]
            matrix[index, :] = matrix[:, index] = 0.
            matrix[index, index] = 1.
            excitation[index, :] = 0.
        self.source_map = np.linalg.solve(matrix, excitation)
        self.wind_map = np.linalg.solve(matrix, self.wind_drive)
        self.vs = self.source_map[self.c.wind_buses]
        self.vw = self.wind_map[self.c.wind_buses]

    def current(self, voltage, s):
        magnitude = np.maximum(abs(voltage), .1)
        requested = np.conj(s) * (voltage / magnitude**2)
        limit = np.minimum(1., self.amp_limit / np.maximum(abs(requested), 1e-12))
        return requested * limit / self.base_mva

    def flow(self, theta: np.ndarray, wind: np.ndarray) -> Meters:
        c = self.c
        emf = self.emf_mag * np.exp(1j * theta)
        s = wind + 1j * self.wind_q
        s *= np.minimum(1., c.wind_rated_mva / np.maximum(abs(s), 1e-12))
        open_voltage = self.vs @ emf
        v = self.wind_voltage
        for _ in range(10):
            current = self.current(v, s)
            candidate = open_voltage + self.vw @ current
            error = abs(candidate - v).max()
            v = candidate
            if error < 1e-9:
                break
        if error >= 1e-9:
            def residual(y):
                voltage = y[:8] + 1j*y[8:]
                diff = voltage - open_voltage - self.vw @ self.current(voltage, s)
                return np.r_[diff.real, diff.imag]
            solved = root(residual, np.r_[v.real, v.imag], tol=1e-10)
            if abs(residual(solved.x)).max() > 1e-8:
                raise FloatingPointError("Power balance did not converge")
            v = solved.x[:8] + 1j*solved.x[8:]
        self.wind_voltage = v
        current = self.current(v, s)
        state = self.source_map @ emf + self.wind_map @ current
        terminal = state[c.gen_buses] * state[c.gen_index].conj() * self.base_mva
        return Meters(terminal.real, abs(terminal), abs(state[:c.nb]),
                      (state[c.wind_buses] * current.conj()).real * self.base_mva)


def run(job):
    spec, step, end, out, storage_mva = job
    folder = out / spec.name
    folder.mkdir(parents=True, exist_ok=True)
    c = Wind39Circuit(storage_rated_mva=storage_mva)
    model = Phasor(c)
    wind_base = c.wind_power_mva.real.copy()
    storage = c.control_indices
    sg = c.sg_indices
    initial = np.array(BASE_CAPACITY)
    capacity = np.roll(initial, spec.rotate) * spec.scale if spec.scale is not None else initial
    soc_energy = capacity.copy()
    exit_times = np.full(8, np.nan)
    times = dict(ramp_start=120., ramp_end=360., drop1=600., drop2=1020.)
    slots = [list(c.wind_buses+1).index(b) for b in (spec.ramp_bus, spec.first_bus, spec.second_bus)]
    wind_table = np.zeros((8, 3))
    if spec.wind:
        for i, (slot, drop) in enumerate(zip(slots, (spec.ramp_drop,spec.first_drop,spec.second_drop),strict=True)):
            wind_table[slot, i] = drop
    if np.any(wind_table.sum(axis=1) > wind_base):
        raise ValueError("Wind drop exceeds available base output")
    def command(t):
        return wind_base - wind_table @ [np.clip((t-120.) / 240., 0., 1.), float(t>=600.), float(t>=1020.)]

    m_inv = 1 / c.baseline_M
    damping = c.baseline_D
    theta_initial = np.asarray(np.angle(c.emf))
    initial_meter = model.flow(theta_initial, wind_base)
    ref = c.pset_w / 1e6
    np.testing.assert_allclose(initial_meter.power_mw, ref, atol=1e-5)
    y = np.r_[theta_initial, np.zeros(10), ref[sg], wind_base]

    def rate(state, target):
        theta, omega, mech, wind = state[:10], state[10:20], state[20:22], state[22:]
        meter = model.flow(theta, wind)
        p_in = ref.copy()
        p_in[sg] = mech
        acc = ((p_in - meter.power_mw) / 1000. - damping * omega) * m_inv
        cfg = c.sg_config
        desired = np.clip(ref[sg] - cfg.governor_w_per_rad_s*omega[sg]/1e6, cfg.minimum_power_w/1e6,
                          cfg.maximum_power_w/1e6)
        return np.r_[np.where(model.active,omega,0.), np.where(model.active,acc,0.),
                     (desired - mech)/cfg.governor_tau_s, (target - wind)/.1], meter

    # Timesteps are chosen to divide 0.2s and the scheduled event times.
    steps_per_sample = round(.2/step)
    assert abs(steps_per_sample*step-.2) < 1e-9
    history = {key: [] for key in ('time','theta','frequency','power','apparent','voltage','wind_power',
                                   'wind_command','soc','active')}
    failure = None
    peak_mva = np.zeros(8)
    max_angle, first_slip = 0., None
    completed_step = 0
    for i in range(round(end / step) + 1):
        t = i * step
        if spec.scale is not None:
            exhausted = model.active[storage] & (soc_energy <= 0.)
            if exhausted.any():
                model.active[storage[exhausted]] = False
                exit_times[exhausted] = t
                y[10+storage[exhausted]] = 0.
                model.configure()
        try:
            left = command(t)
            d1, meters = rate(y,left)
            volt = meters.voltage_pu
            if not np.isfinite(y).all() or not np.isfinite(volt).all():
                raise FloatingPointError("Nonfinite electrical state")
        except FloatingPointError as exc:
            failure = dict(time_s=t,error=str(exc))
            break
        peak_mva = np.maximum(peak_mva, meters.apparent_mva[storage])
        angular = float(np.ptp((y[:10]-theta_initial)[model.active]))
        max_angle = max(max_angle,angular)
        if angular >= 2*np.pi and first_slip is None:
            first_slip = t
        completed_step = i
        if i % steps_per_sample == 0 or i == round(end/step):
            for key, value in zip(history,(t, y[:10].copy(), 60+y[10:20]/(2*np.pi), meters.power_mw,
                                           meters.apparent_mva, volt, meters.wind_mw,left,
                                           soc_energy/capacity,model.active.copy()),strict=True):
                history[key].append(value)
        if i == round(end / step):
            break
        mid = command(t+step/2)
        # End of each integration interval uses its left limit at a step event.
        right = command(t+step-1e-8)
        try:
            d2, a = rate(y+step*d1/2,mid)
            d3, b = rate(y+step*d2/2,mid)
            d4, c4 = rate(y+step*d3,right)
        except FloatingPointError as exc:
            failure = dict(time_s=t,error=str(exc))
            break
        if spec.scale is not None:
            p = (meters.power_mw[storage]+2*a.power_mw[storage]+2*b.power_mw[storage]+c4.power_mw[storage])/6
            soc_energy = np.clip(soc_energy - (np.maximum(p,0)/ETA + ETA*np.minimum(p,0))*step/3600.,0.,capacity)
        y += step*(d1+2*d2+2*d3+d4)/6.
        # Keep absolute phase bounded without changing power or relative angles.
        y[:10] -= y[1]
    np.savez_compressed(folder/'signals.npz', **{key:np.asarray(value) for key,value in history.items()})
    payload = dict(scenario=asdict(spec), map_id='GRID39-Y8', backend='balanced_fundamental_phasor_RK4',
                   source_buses=(c.gen_buses+1).tolist(), wind_buses=(c.wind_buses+1).tolist(),
                   baseline_M=c.baseline_M.tolist(),baseline_D=c.baseline_D.tolist(),fixed_md=True,
                   requested_end_s=end,last_integrated_s=completed_step*step,step_s=step, recorded_s=.2,
                   electrical_storage_nominal_mva=c.vsg_rated_mva, storage_peak_mva=peak_mva.tolist(),
                   usable_capacity_mwh=capacity.tolist() if spec.scale is not None else None,
                   storage_exit_s=[float(t) if np.isfinite(t) else None for t in exit_times],
                   max_active_relative_angle_rad=max_angle, first_slip_s=first_slip, energy_efficiency=ETA,
                   wind_initial_mw=wind_base.tolist(), equilibrium_terminal_ref_mw=ref.tolist(),
                   schedule_s=times if spec.wind else {}, failure=failure)
    (folder/'result.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    print(spec.name, completed_step*step, failure, payload['storage_exit_s'], flush=True)
    return payload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--end',type=float,default=1800.)
    p.add_argument('--step',type=float,default=.025)
    p.add_argument('--workers',type=int,default=10)
    p.add_argument('--storage-mva', type=float, default=30.)
    p.add_argument('--no-soc', action='store_true')
    p.add_argument('--cases',nargs='+',choices=[c.name for c in CASES],default=[c.name for c in CASES])
    args=p.parse_args()
    if not np.isfinite(args.storage_mva) or args.storage_mva <= 15.:
        p.error('Storage rating must be finite and greater than the 15 MW initial dispatch')
    if (args.storage_mva != 30. or args.no_soc) and args.out.resolve() == OUT.resolve():
        p.error('Specify a separate output directory for changed experiment settings')
    if args.step <= 0 or args.end <= 0 or args.workers < 1 or not np.isclose(
            round(.2 / args.step) * args.step, .2, rtol=0, atol=1e-9):
        p.error('Positive horizon/workers required; the step must divide 0.2 s')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        selected = [replace(spec, scale=None) if args.no_soc else spec for spec in CASES if spec.name in args.cases]
        list(pool.map(run,[(spec,args.step,args.end,args.out,args.storage_mva) for spec in selected]))


if __name__=='__main__':
    main()
