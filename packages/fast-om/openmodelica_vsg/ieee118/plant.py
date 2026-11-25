"""Sparse three-phase EMT integration in an exact rotating coordinate frame.

All 1350 RLC electrical states remain. Complex coordinates are a numerical
representation: instantaneous physical state is Im(z*exp(j*omega*t)).
An L-stable second-order SDIRK integrator handles the stiff short circuit.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu

from .network import BASE, OMEGA, PHASES, VREF, ZREF, Circuit

GAMMA = 1-1/np.sqrt(2.)


class FaultPlant:
    def __init__(self, n_envs: int, h: float = .001, dt: float = .01,
                 fault_buses: tuple[int, ...] = (69,), fault_on: float = 10.):
        if n_envs < 1 or h <= 0 or h > .001 or abs(dt/h-round(dt/h)) > 1e-8:
            raise ValueError('Positive integration step <=1ms must divide decision interval')
        self.circuit = Circuit(tuple(fault_buses)); c = self.circuit
        self.n_envs = n_envs; self.ng = c.ng; self.dt = dt; self.h = h; self.fault_on = fault_on
        self.baseline_M = c.baseline_M; self.baseline_D = c.baseline_D; self.pset_w = c.pset_w
        self.machine_ids = tuple(map(str, c.gen_buses+1)); self.state_dim = c.nx
        self.x = np.empty((n_envs, c.nx), complex)
        self.theta = np.empty((n_envs, self.ng)); self.delta_omega = np.zeros_like(self.theta)
        self.time = np.zeros(n_envs); self.duration = np.zeros(n_envs)
        self.masks = np.zeros((n_envs, len(c.fault_buses)), int)
        self.actual_open = np.full((n_envs, len(c.fault_buses)*3), -1.)
        self.sign_at_command = np.zeros_like(self.actual_open)
        self.ref_theta = np.empty_like(self.theta); self.max_slip = np.zeros(n_envs)
        self.first_slip = np.full(n_envs, -1.); self._cache = {}
        self.reset()

    @property
    def mask(self):
        return np.any(self.masks != 0, axis=1).astype(int)

    def reset(self, indices=None, durations=None):
        ids = np.arange(self.n_envs) if indices is None else np.asarray(indices, int)
        if durations is not None:
            values = np.broadcast_to(np.asarray(durations), (len(ids),))
            if not np.isfinite(values).all() or np.any(values < 0): raise ValueError('Invalid duration')
            self.duration[ids] = values
        self.x[ids] = self.circuit.initial
        self.theta[ids] = np.angle(self.circuit.emf); self.delta_omega[ids] = 0; self.time[ids] = 0
        self.masks[ids] = 0; self.actual_open[ids] = -1; self.sign_at_command[ids] = 0
        self.ref_theta[ids] = self.theta[ids]; self.max_slip[ids] = 0; self.first_slip[ids] = -1
        return self.observe()

    def _solver(self, masks, h):
        key = tuple(map(int, masks)), round(h, 10)
        if key not in self._cache:
            e = diags(self.circuit.e, format='csc')
            k = self.circuit.matrix(key[0]).astype(complex)-1j*OMEGA*e
            lu = splu(e-GAMMA*h*k)
            self._cache[key] = k, lu
        return self._cache[key]

    def _source(self, theta, time):
        # theta is a continuously unwrapped physical angle, retaining slip evidence.
        relative = theta-OMEGA*time[:, None]
        return (np.abs(self.circuit.emf)[None, :, None]*np.exp(1j*(relative[..., None]+PHASES))).reshape(len(theta), -1)

    def _physical(self, z, time):
        return np.imag(z*np.exp(1j*OMEGA*time[:, None]))

    def _power(self, z, time):
        real = self._physical(z, time).reshape(len(z), -1, 3)
        voltage = real[:, self.circuit.gen_buses]
        current = real[:, self.circuit.gen_index]
        return (2/3)*BASE*np.sum(voltage*current, axis=2)

    def _events(self):
        tick = np.rint(self.time*10000).astype(np.int64)
        on_tick = round(self.fault_on*10000)
        opening_tick = on_tick+np.rint(self.duration*10000).astype(np.int64)
        self.masks[(tick == on_tick)&(self.duration > 0)] = 7
        pending = (self.duration > 0)&(tick >= opening_tick)&(np.any(self.masks != 0, axis=1))
        # Contacts are checked on the inherited 100us clock even at finer RK steps.
        pending &= np.abs(self.time*10000-tick) < 1e-5
        ids = np.flatnonzero(pending)
        if not len(ids): return
        real = self._physical(self.x[ids], self.time[ids]).reshape(len(ids), -1, 3)
        for j, bus in enumerate(self.circuit.fault_buses):
            masks = self.masks[ids, j]
            g = ZREF*(1e-6+1000*((masks[:, None] & (1 << np.arange(3))) != 0))
            neutral = (.01/ZREF)*(real[:, bus-1]*g).sum(1)/(1+(.01/ZREF)*g.sum(1))
            current = real[:, bus-1]-neutral[:, None]
            for p in range(3):
                col = 3*j+p; prior = self.sign_at_command[ids, col].copy()
                closed = (masks & (1 << p)) != 0
                self.sign_at_command[ids, col] = np.where(closed & (prior == 0), np.where(current[:, p] >= 0, 1, -1), prior)
                opening = closed & (((prior == 0)&(current[:, p] == 0)) | ((prior != 0)&(prior*current[:, p] <= 0)))
                target = ids[opening]
                self.masks[target, j] &= ~(1 << p); self.actual_open[target, col] = self.time[target]

    def step(self, M, D):
        M, D = np.asarray(M), np.asarray(D)
        if M.shape != self.theta.shape or D.shape != self.theta.shape or np.any(M <= 0) or np.any(D < 0) or not np.isfinite(M).all() or not np.isfinite(D).all():
            raise ValueError('Invalid M/D arrays')
        target = self.time+self.dt
        while np.any(self.time < target-1e-10):
            self._events(); left = target-self.time
            near = (self.duration > 0)&(((self.time >= self.fault_on-.002-1e-10)&(self.time < self.fault_on+.03))|
                      ((self.time >= self.fault_on+self.duration-.002-1e-10)&(self.time < self.fault_on+self.duration+.04)))
            step_sizes = np.where(near, min(self.h, .0001), self.h)
            step_sizes = np.minimum(step_sizes, left)
            # Do not cross the switching command boundary with a coarse step.
            for boundary in (np.full(self.n_envs, self.fault_on), self.fault_on+self.duration):
                distance = boundary-self.time
                step_sizes = np.where((distance > 1e-10)&(distance < step_sizes-1e-10), distance, step_sizes)
            for h in np.unique(np.round(step_sizes[left > 1e-10], 10)):
                for masks in np.unique(self.masks[(np.abs(step_sizes-h) < 1e-9)&(left > 1e-10)], axis=0):
                    ids = np.flatnonzero((np.abs(step_sizes-h) < 1e-9)&(left > 1e-10)&np.all(self.masks == masks, axis=1))
                    k, lu = self._solver(masks, h)
                    time = self.time[ids]; theta = self.theta[ids]; omega = self.delta_omega[ids]
                    z = self.x[ids]
                    accel = ((self.pset_w-self._power(z, time))/1e9-D[ids]*omega)/M[ids]
                    theta_end = theta+h*(OMEGA+omega)+.5*h*h*accel
                    theta_stage = theta+GAMMA*h*(OMEGA+omega)+.5*(GAMMA*h)**2*accel
                    forcing_stage = self.circuit.b@self._source(theta_stage, time+GAMMA*h).T
                    forcing_end = self.circuit.b@self._source(theta_end, time+h).T
                    ez = self.circuit.e[:, None]*z.T
                    stage = lu.solve(ez+GAMMA*h*forcing_stage)
                    end = lu.solve(ez+h*(1-GAMMA)*(k@stage+forcing_stage)+GAMMA*h*forcing_end).T
                    accel_end = ((self.pset_w-self._power(end, time+h))/1e9-D[ids]*(omega+h*accel))/M[ids]
                    omega_end = omega+.5*h*(accel+accel_end)
                    self.theta[ids] = theta+h*(OMEGA+.5*(omega+omega_end))
                    self.delta_omega[ids] = omega_end; self.x[ids] = end; self.time[ids] += h
                    displacement = self.theta[ids]-self.ref_theta[ids]
                    slip = np.ptp(displacement, axis=1)
                    self.max_slip[ids] = np.maximum(self.max_slip[ids], slip)
                    failed = (slip >= 2*np.pi)&(self.first_slip[ids] < 0)
                    self.first_slip[ids[failed]] = self.time[ids[failed]]
        return self.observe()

    def observe(self):
        real = self._physical(self.x, self.time).reshape(self.n_envs, -1, 3)
        abc = real[:, :118]; voltage = VREF*np.sqrt((2/9)*np.sum((abc-np.roll(abc, -1, axis=2))**2, axis=2))
        return dict(frequency=60+self.delta_omega/(2*np.pi), theta=self.theta.copy(),
                    power=self._power(self.x, self.time), voltage=voltage,
                    source_voltage=voltage[:, self.circuit.gen_buses], time=self.time.copy())
