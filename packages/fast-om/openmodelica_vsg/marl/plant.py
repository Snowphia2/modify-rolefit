"""Batched three-phase EMT network with nonlinear VSG swing controllers.

The six exported networks retain every passive electrical state.  The VSG
voltage commands and swing equations are integrated here.  A pre-event,
20-second trajectory from the original zero controller state is cached once
per load fraction and restored on episode reset.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MATRICES = ROOT / "build" / "marl_linear"
OMEGA_BASE = 120.0 * math.pi
SOURCE_AMPLITUDE = 17960.739030023095
PHASE_SHIFTS = np.array([0.0, -2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0])
S_BASE = 1.0e9
FRACTIONS = (3, 4, 5)


class _LinearNetwork:
    """One fixed topology and its precomputed electrical state transition."""

    def __init__(self, path: Path, h: float, expected_names: tuple | None,
                 voltage_node_indices: NDArray, method: str) -> None:
        with np.load(path, allow_pickle=False) as data:
            self.a = np.asarray(data["A"], dtype=np.float64)
            self.b = np.asarray(data["B"], dtype=np.float64)
            self.c = np.asarray(data["C"], dtype=np.float64)
            self.d = np.asarray(data["D"], dtype=np.float64)
            self.x0 = np.asarray(data["x0"], dtype=np.float64)
            self.u0 = np.asarray(data["u0"], dtype=np.float64)
            self.y0 = (np.asarray(data["y0"], dtype=np.float64)
                       if "y0" in data else np.zeros(self.c.shape[0]))
            self.f0 = (np.asarray(data["f0"], dtype=np.float64)
                       if "f0" in data else np.zeros(self.a.shape[0]))
            names = tuple(tuple(str(s) for s in data[key]) for key in
                          ("state_names", "input_names", "output_names"))
        self.state_names, self.input_names, self.output_names = names
        if expected_names is not None and names != expected_names:
            raise ValueError(f"State/input/output order differs in {path}")
        nx, nu, ny = self.a.shape[0], self.b.shape[1], self.c.shape[0]
        if (self.a.shape, self.b.shape, self.c.shape, self.d.shape) != (
            (nx, nx), (nx, nu), (ny, nx), (ny, nu)
        ) or nu != 30 or ny != 180:
            raise ValueError(f"Unexpected linear model dimensions in {path}")
        if self.x0.shape != (nx,) or self.u0.shape != (nu,) or self.y0.shape != (ny,):
            raise ValueError(f"Invalid operating point dimensions in {path}")
        if self.f0.shape != (nx,):
            raise ValueError(f"Invalid state derivative dimensions in {path}")
        if method == "harmonic_foh":
            if np.any(self.x0) or np.any(self.u0) or np.any(self.f0):
                raise ValueError("harmonic_foh requires zero x0, u0, and f0")
            # The balanced source is Im(z(t) exp(i*omega*t)).  The envelope
            # z(t) is linearly interpolated, while the 60 Hz carrier is
            # integrated exactly by shifting A to A-i*omega*I.
            augmented = np.zeros((nx + 2 * nu, nx + 2 * nu), dtype=np.complex128)
            augmented[:nx, :nx] = self.a - 1j * OMEGA_BASE * np.eye(nx)
            augmented[:nx, nx:nx + nu] = self.b
            augmented[nx:nx + nu, nx + nu:] = np.eye(nu)
            transition = expm(h * augmented)
            carrier = np.exp(1j * OMEGA_BASE * h)
            self.f = np.real(carrier * transition[:nx, :nx])
            integral_u = transition[:nx, nx:nx + nu]
            integral_s = transition[:nx, nx + nu:] / h
            c_start = carrier * (integral_u - integral_s)
            c_end = integral_s
            self.g_start = np.real(c_start)
            self.g_end = np.real(c_end)
            self.g_start_cos = np.imag(c_start)
            self.g_end_cos = np.imag(c_end)
            self.bias = np.zeros(nx)
        elif method == "foh":
            # u(t) = u_start + (u_end-u_start)*t/h.  The first 30
            # augmented states hold u_start; the next 30 hold its slope.
            # One final constant state represents the affine derivative f0.
            augmented = np.zeros((nx + 2 * nu + 1, nx + 2 * nu + 1))
            augmented[:nx, :nx] = self.a
            augmented[:nx, nx:nx + nu] = self.b
            augmented[:nx, -1] = self.f0
            augmented[nx:nx + nu, nx + nu:nx + 2 * nu] = np.eye(nu)
            transition = expm(h * augmented)
            self.f = transition[:nx, :nx]
            integral_u = transition[:nx, nx:nx + nu]
            self.g_end = transition[:nx, nx + nu:nx + 2 * nu] / h
            self.g_start = integral_u - self.g_end
            self.bias = transition[:nx, -1]
        elif method == "tustin":
            identity = np.eye(nx)
            left = identity - 0.5 * h * self.a
            # Solve once; never invert a matrix in the substep loop.
            self.f = np.linalg.solve(left, identity + 0.5 * h * self.a)
            self.g_start = np.linalg.solve(left, 0.5 * h * self.b)
            self.g_end = self.g_start
            self.bias = np.linalg.solve(left, h * self.f0)
        else:
            raise ValueError("method must be 'harmonic_foh', 'foh', or 'tustin'")
        self.method = method
        if not all(np.isfinite(array).all() for array in
                   (self.f, self.g_start, self.g_end, self.bias)):
            raise FloatingPointError(f"Nonfinite {method} transition in {path}")
        self.current_index = self._indices("sourceCurrent", 30)
        self.source_voltage_index = self._indices("sourceNodeVoltage", 30)
        self.node_voltage_index = self._indices("nodeVoltage", 120)[voltage_node_indices]
        self.power_index = np.concatenate((self.current_index, self.source_voltage_index))
        self.power_c = self.c[self.power_index]
        self.power_d = self.d[self.power_index]
        self.power_y0 = self.y0[self.power_index]
        self.digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]

    def _indices(self, name: str, count: int) -> NDArray[np.intp]:
        names = {key: i for i, key in enumerate(self.output_names)}
        try:
            return np.asarray([names[f"{name}[{i}]"] for i in range(1, count + 1)],
                              dtype=np.intp)
        except KeyError as error:
            raise ValueError(f"Missing {name} output: {error}") from error

    def advance(self, x: NDArray, u_start: NDArray, u_end: NDArray) -> NDArray:
        """Advance the linear electrical states under a linearly varying input."""
        result = (self.x0 + (x - self.x0) @ self.f.T
                  + (u_start - self.u0) @ self.g_start.T
                  + (u_end - self.u0) @ self.g_end.T + self.bias)
        if self.method == "harmonic_foh":
            result += self._cosine_quadrature(u_start) @ self.g_start_cos.T
            result += self._cosine_quadrature(u_end) @ self.g_end_cos.T
        return result

    @staticmethod
    def _cosine_quadrature(u: NDArray) -> NDArray:
        phases = u.reshape(-1, 10, 3)
        return ((np.roll(phases, -2, axis=2) - np.roll(phases, -1, axis=2))
                / math.sqrt(3.0)).reshape(-1, 30)

    def power(self, x: NDArray, u: NDArray) -> NDArray:
        """Measured P = sum(three branch.n voltages * branch currents)."""
        y = (x - self.x0) @ self.power_c.T
        y += (u - self.u0) @ self.power_d.T
        y += self.power_y0
        return np.sum(y[:, :30].reshape(-1, 10, 3)
                      * y[:, 30:].reshape(-1, 10, 3), axis=2)

    def output(self, x: NDArray, u: NDArray) -> tuple[NDArray, NDArray]:
        y = ((x - self.x0) @ self.c.T + (u - self.u0) @ self.d.T + self.y0)
        power = np.sum(y[:, self.current_index].reshape(-1, 10, 3)
                       * y[:, self.source_voltage_index].reshape(-1, 10, 3), axis=2)
        abc = y[:, self.node_voltage_index].reshape(-1, 39, 3)
        # Three-phase instantaneous line-to-line RMS; zero-sequence voltage
        # cancels, including during an unbalanced electrical transient.
        differences = abc - np.roll(abc, -1, axis=2)
        voltage = np.sqrt(np.sum(differences * differences, axis=2) / 3.0)
        return power, voltage


class LinearPlant:
    """Batch of ten-machine EMT systems with independent load fractions.

    ``step(M, D)`` accepts arrays [N,10].  The baseline is warm-started under
    the pre-event topology.  The first episode step uses the post-event load
    topology, so episode time zero denotes the load switching instant.
    """

    def __init__(
        self,
        n_envs: int,
        fractions: NDArray | list[int] | tuple[int, ...],
        matrices_dir: Path | str = DEFAULT_MATRICES,
        dt: float = 0.01,
        h: float = 0.0001,
        snapshot_dir: Path | str | None = None,
        warmup_seconds: float = 20.0,
        method: str = "harmonic_foh",
    ) -> None:
        if n_envs <= 0 or h <= 0 or dt <= 0 or warmup_seconds < 0:
            raise ValueError("n_envs, dt, h must be positive and warmup nonnegative")
        self.substeps = int(round(dt / h))
        if self.substeps < 1 or not math.isclose(self.substeps * h, dt, abs_tol=1e-12):
            raise ValueError("dt must be an integer multiple of h")
        self.warmup_steps = int(round(warmup_seconds / h))
        if not math.isclose(self.warmup_steps * h, warmup_seconds, abs_tol=1e-10):
            raise ValueError("warmup_seconds must be an integer multiple of h")
        self.n_envs = n_envs
        self.dt = float(dt)
        self.h = float(h)
        self.warmup_seconds = float(warmup_seconds)
        if method not in ("harmonic_foh", "foh", "tustin"):
            raise ValueError("method must be 'harmonic_foh', 'foh', or 'tustin'")
        self.method = method
        self.matrices_dir = Path(matrices_dir)
        self.snapshot_dir = (Path(snapshot_dir) if snapshot_dir is not None
                             else self.matrices_dir / "snapshots")
        manifest = json.loads((self.matrices_dir / "manifest.json").read_text())
        voltage_node_indices = np.asarray(manifest["voltage_node_indices"], dtype=np.intp)
        if (voltage_node_indices.shape != (117,)
                or np.any(voltage_node_indices < 0)
                or np.any(voltage_node_indices >= 120)
                or len(np.unique(voltage_node_indices)) != 117):
            raise ValueError("voltage_node_indices must select 117 distinct node phases")
        self.machine_ids = tuple(str(i) for i in manifest["machine_ids"])
        if len(self.machine_ids) != 10:
            raise ValueError("Manifest must contain ten machine IDs")
        self.pset_w = self._read_pset(manifest)
        self.networks: dict[tuple[int, str], _LinearNetwork] = {}
        names = None
        for fraction in FRACTIONS:
            for period in ("pre", "post"):
                key = f"f{fraction}_{period}"
                path = self.matrices_dir / manifest["scenarios"][key]["file"]
                network = _LinearNetwork(path, self.h, names, voltage_node_indices,
                                         self.method)
                names = (network.state_names, network.input_names,
                         network.output_names)
                self.networks[fraction, period] = network
        self.state_dim = self.networks[3, "pre"].a.shape[0]
        self.fractions = self._validate_fractions(fractions, n_envs)
        self.x = np.zeros((n_envs, self.state_dim), dtype=np.float64)
        self.theta = np.zeros((n_envs, 10), dtype=np.float64)
        self.delta_omega = np.zeros((n_envs, 10), dtype=np.float64)
        self.time = np.zeros(n_envs, dtype=np.float64)
        self._snapshots: dict[int, tuple[NDArray, NDArray, NDArray]] = {}
        self.reset()

    def _read_pset(self, manifest: dict) -> NDArray:
        if "pset_w" in manifest:
            pset = np.asarray(manifest["pset_w"], dtype=np.float64)
        else:
            # Backward compatibility with early exports lacking pset_w.
            import re
            model = (ROOT / "modelica" / "VSG39" / "Network.mo").read_text()
            found = dict(re.findall(r"Controls\.Original control_(\d+)\(Pset_W=([\d.]+)", model))
            pset = np.asarray([float(found[machine]) for machine in self.machine_ids])
        if pset.shape != (10,) or not np.isfinite(pset).all():
            raise ValueError("Manifest pset_w must contain ten finite values")
        return pset

    @staticmethod
    def _validate_fractions(fractions: NDArray | list[int] | tuple[int, ...],
                            count: int) -> NDArray[np.int64]:
        raw = np.asarray(fractions)
        if raw.shape != (count,) or not np.isin(raw, FRACTIONS).all():
            raise ValueError(f"fractions must be shape [{count}] with values 3, 4, or 5")
        return raw.astype(np.int64)

    @staticmethod
    def _source_voltage(theta: NDArray) -> NDArray:
        return (SOURCE_AMPLITUDE * np.sin(theta[..., None] + PHASE_SHIFTS)
                ).reshape(theta.shape[0], 30)

    def _substep(self, indices: NDArray, network: _LinearNetwork,
                 inertia: NDArray, damping: NDArray) -> None:
        x = self.x[indices]
        theta = self.theta[indices]
        delta_omega = self.delta_omega[indices]
        u_start = self._source_voltage(theta)
        p_start = network.power(x, u_start)
        accel_start = ((self.pset_w - p_start) / S_BASE
                       - damping * delta_omega) / inertia
        theta_predict = (theta + self.h * (OMEGA_BASE + delta_omega)
                         + 0.5 * self.h * self.h * accel_start)
        u_end = self._source_voltage(theta_predict)
        x_end = network.advance(x, u_start, u_end)
        p_end = network.power(x_end, u_end)
        delta_predict = delta_omega + self.h * accel_start
        accel_end = ((self.pset_w - p_end) / S_BASE
                     - damping * delta_predict) / inertia
        delta_end = delta_omega + 0.5 * self.h * (accel_start + accel_end)
        theta_end = theta + self.h * (OMEGA_BASE + 0.5 * (delta_omega + delta_end))
        self.x[indices] = x_end
        self.theta[indices] = theta_end
        self.delta_omega[indices] = delta_end

    def _snapshot(self, fraction: int) -> tuple[NDArray, NDArray, NDArray]:
        if fraction in self._snapshots:
            return self._snapshots[fraction]
        network = self.networks[fraction, "pre"]
        cache_parameters = (f"method={self.method};h={self.h:.17g};"
                            f"warmup={self.warmup_seconds:.17g};"
                            f"pset={self.pset_w.tobytes().hex()};"
                            f"algorithm={hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}")
        cache_digest = hashlib.sha256(cache_parameters.encode()).hexdigest()[:16]
        filename = (f"f{fraction}_pre_{self.warmup_steps}steps_"
                    f"{network.digest}_{cache_digest}.npz")
        path = self.snapshot_dir / filename
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                snapshot = (data["x"].copy(), data["theta"].copy(),
                            data["delta_omega"].copy())
        else:
            # Temporarily allocate a one-environment state without disturbing
            # the running batch.  This computation is performed only once.
            x = network.x0[None, :].copy()
            theta = np.zeros((1, 10), dtype=np.float64)
            delta_omega = np.zeros((1, 10), dtype=np.float64)
            m = np.full((1, 10), 0.02)
            d = np.full((1, 10), 0.2)
            for _ in range(self.warmup_steps):
                u_start = self._source_voltage(theta)
                p_start = network.power(x, u_start)
                a_start = ((self.pset_w - p_start) / S_BASE - d * delta_omega) / m
                theta_pred = (theta + self.h * (OMEGA_BASE + delta_omega)
                              + 0.5 * self.h * self.h * a_start)
                u_end = self._source_voltage(theta_pred)
                x_end = network.advance(x, u_start, u_end)
                p_end = network.power(x_end, u_end)
                a_end = ((self.pset_w - p_end) / S_BASE
                         - d * (delta_omega + self.h * a_start)) / m
                delta_end = delta_omega + 0.5 * self.h * (a_start + a_end)
                theta = theta + self.h * (OMEGA_BASE + 0.5 * (delta_omega + delta_end))
                delta_omega = delta_end
                x = x_end
            snapshot = (x[0], theta[0], delta_omega[0])
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, x=snapshot[0], theta=snapshot[1],
                                delta_omega=snapshot[2])
            temporary.replace(path)
        if snapshot[0].shape != (self.state_dim,) or snapshot[1].shape != (10,) \
                or snapshot[2].shape != (10,):
            raise ValueError(f"Invalid warmup snapshot {path}")
        if not all(np.isfinite(value).all() for value in snapshot):
            raise FloatingPointError(f"Nonfinite warmup snapshot {path}")
        self._snapshots[fraction] = snapshot
        return snapshot

    def reset(self, indices: NDArray | list[int] | None = None,
              fractions: NDArray | list[int] | None = None) -> dict[str, NDArray]:
        """Restore per-fraction pre-event snapshots for selected environments."""
        selected = (np.arange(self.n_envs) if indices is None
                    else np.asarray(indices, dtype=np.intp))
        if selected.ndim != 1 or np.any(selected < 0) or np.any(selected >= self.n_envs):
            raise ValueError("indices must be one-dimensional valid environment IDs")
        if fractions is not None:
            assigned = self._validate_fractions(fractions, len(selected))
            self.fractions[selected] = assigned
        for fraction in np.unique(self.fractions[selected]):
            target = selected[self.fractions[selected] == fraction]
            x, theta, delta_omega = self._snapshot(int(fraction))
            self.x[target] = x
            self.theta[target] = theta
            self.delta_omega[target] = delta_omega
            self.time[target] = self.warmup_seconds
        return self.observe()

    def observe(self) -> dict[str, NDArray]:
        """Evaluate all outputs once, with each environment's current topology."""
        power = np.empty((self.n_envs, 10), dtype=np.float64)
        voltage = np.empty((self.n_envs, 39), dtype=np.float64)
        u = self._source_voltage(self.theta)
        for fraction in FRACTIONS:
            for period in ("pre", "post"):
                at_event = self.time <= self.warmup_seconds + 1e-12
                indices = np.flatnonzero((self.fractions == fraction)
                                         & (at_event if period == "pre" else ~at_event))
                if len(indices):
                    network = self.networks[fraction, period]
                    power[indices], voltage[indices] = network.output(self.x[indices], u[indices])
        return {
            "frequency": ((OMEGA_BASE + self.delta_omega) / (2.0 * math.pi)).copy(),
            "theta": self.theta.copy(),
            "power": power,
            "voltage": voltage,
            "time": self.time.copy(),
        }

    def step(self, M: NDArray, D: NDArray) -> dict[str, NDArray]:
        """Advance all environments by ``dt`` using 100 us EMT substeps."""
        inertia = np.asarray(M, dtype=np.float64)
        damping = np.asarray(D, dtype=np.float64)
        if inertia.shape != (self.n_envs, 10) or damping.shape != (self.n_envs, 10):
            raise ValueError("M and D must each have shape [n_envs, 10]")
        if not np.isfinite(inertia).all() or not np.isfinite(damping).all() \
                or np.any(inertia <= 0) or np.any(damping < 0):
            raise ValueError("M must be positive; D must be nonnegative; all finite")
        groups = [(np.flatnonzero(self.fractions == fraction), self.networks[fraction, "post"])
                  for fraction in FRACTIONS]
        for _ in range(self.substeps):
            for indices, network in groups:
                if len(indices):
                    self._substep(indices, network, inertia[indices], damping[indices])
        self.time += self.dt
        return self.observe()
