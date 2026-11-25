"""MAPPO modeling ablations with causal windows and current-condition context."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math
import numpy as np

from .backends import ElectricalBackend
from .controllers import RelativeActionAdapter
from .features import PotentialReward, kang_observation, kang_reward
from .specs import TaskSpec


@dataclass(frozen=True)
class ModelingConfig:
    observation: str = "base"
    reward: str = "tracking"
    deviation_window_s: float = .2
    potential_scale: float = 1.
    gamma: float = .99
    failure_penalty: float = 1.
    action_factor: float = 4.
    action_smoothing: float = .2
    context_version: int = 1
    information_mode: str = "legacy"

    def __post_init__(self):
        if self.observation not in {"base", "stab"} or self.reward not in {"tracking", "stab"}:
            raise ValueError("Unknown modeling profile")
        if not math.isfinite(self.deviation_window_s) or self.deviation_window_s <= 0:
            raise ValueError("Deviation window must be positive")
        if self.information_mode not in {"legacy", "common_causal"}:
            raise ValueError("Unknown information mode")
        if self.context_version not in {1, 2}:
            raise ValueError("Unknown current-equipment context version")


PROFILES = {
    "mappo_tracking": ("base", "tracking"),
    "mappo_stab_obs_tracking": ("stab", "tracking"),
    "mappo_stab_reward": ("base", "stab"),
    "mappo_stab": ("stab", "stab"),
}


class WindowExtrema:
    """Segment-tree sliding min/max; exact causal timestamps, bounded memory."""
    def __init__(self, dimensions: int, max_samples: int, window_s: float):
        self.leaves = 1 << (max_samples-1).bit_length()
        self.minimum = np.full((2*self.leaves, dimensions), np.inf)
        self.maximum = np.full((2*self.leaves, dimensions), -np.inf)
        self.queue: deque[tuple[float, int]] = deque()
        self.counter = 0
        self.window_s = window_s

    def _set(self, slot: int, low: np.ndarray | float, high: np.ndarray | float):
        node = self.leaves+slot
        self.minimum[node], self.maximum[node] = low, high
        while node > 1:
            node //= 2
            self.minimum[node] = np.minimum(self.minimum[2*node], self.minimum[2*node+1])
            self.maximum[node] = np.maximum(self.maximum[2*node], self.maximum[2*node+1])

    def push(self, time: float, value: np.ndarray):
        if self.queue and time <= self.queue[-1][0]:
            raise ValueError("Window samples must have increasing timestamps")
        while self.queue and self.queue[0][0] < time-self.window_s-1e-9:
            _, slot = self.queue.popleft()
            self._set(slot, np.inf, -np.inf)
        slot = self.counter % self.leaves
        if any(old_slot == slot for _, old_slot in self.queue):
            raise ValueError("Window capacity is too small for sample rate")
        self._set(slot, value, value)
        self.queue.append((time, slot))
        self.counter += 1
        return self.minimum[1].copy(), self.maximum[1].copy()


class TaskHistory:
    """A vector normal region combines frequency, oscillation and relative angle.

    The scalar regulated variable is the worst threshold-normalized component;
    tolerance is one. STAB RMS is computed from its nonnegative excess.
    """
    def __init__(self, n_agents: int, task: TaskSpec, decision_s: float, deviation_window_s: float):
        self.task = task
        self.n = n_agents
        self.a, self.b = np.triu_indices(n_agents, k=1)
        self.width = math.ceil(task.confirmation_s/decision_s)+2
        dimensions = 2*n_agents+2*len(self.a)
        self.extrema = WindowExtrema(dimensions, self.width, task.confirmation_s)
        self.deviation_window_s = deviation_window_s
        self.excess: deque[tuple[float, float]] = deque()
        self.d = 0.
        self.delta_d = 0.
        self.normal = True
        self.components: dict[str, float] = {}

    def push(self, signals: dict) -> None:
        if len(signals["time"]) != 1:
            raise ValueError("TaskHistory currently monitors one environment")
        time = float(signals["time"][0])
        f, theta = signals["frequency"][0], signals["theta"][0]
        live = np.asarray(signals.get("active_agents", np.ones((1, self.n), bool)))
        if live.shape != (1, self.n) or live.dtype != bool or not live.any():
            raise ValueError("Active source mask must be boolean and retain an operating source")
        live = live[0]
        operating_pair = live[self.a] & live[self.b]
        pairs = theta[self.a]-theta[self.b]
        value = np.r_[f, pairs, f[self.a]-f[self.b], np.abs(f-self.task.reference_hz)]
        low, high = self.extrema.push(time, value)
        angle_slice = slice(self.n, self.n+len(self.a))
        spread_slice = slice(self.n+len(self.a), self.n+2*len(self.a))
        # Current operating pairs select their complete causal histories. A retired
        # oscillator no longer defines grid recovery, including its earlier samples.
        spread = np.maximum(np.abs(high[spread_slice]), np.abs(low[spread_slice]))
        angle = high[angle_slice]-low[angle_slice]
        self.components = dict(spread=float(spread[operating_pair].max(initial=0.)/self.task.spread_hz),
                               oscillation=float((high[:self.n]-low[:self.n])[live].max()/self.task.oscillation_hz),
                               angle=float(angle[operating_pair].max(initial=0.)*180/np.pi/self.task.angle_change_deg))
        if self.task.mode == "rated_frequency":
            self.components["rated_error"] = float(high[-self.n:][live].max()/self.task.rated_error_hz)
        regulated = max(self.components.values()) if self.task.mode != "survival" else 0.
        self.normal = regulated < 1.
        self.excess.append((time, max(0., regulated-1.)))
        while self.excess and self.excess[0][0] < time-self.deviation_window_s-1e-9:
            self.excess.popleft()
        before = self.d
        self.d = float(np.sqrt(np.mean([e**2 for _, e in self.excess])))
        self.delta_d = self.d-before


def current_context(backend: ElectricalBackend, version: int = 1) -> np.ndarray:
    """Current equipment/command monitor only. No future schedule or time-to-clear."""
    plant = backend.plant
    load, source = 0., 0.
    active = getattr(plant, "active_events", set())
    for event in getattr(plant, "power_events", ()):
        if event.event_id in active:
            if event.kind == "load_z":
                load += event.amplitude/1000.
            elif event.kind == "source_power":
                source += event.amplitude/1000.
    fault = float(np.any(plant.mask != 0))
    context = np.array([load, source, fault], dtype=np.float32)
    if version == 2:
        operating = plant.operating_mask()
        external = getattr(plant.circuit, "external_indices", np.array([], int))
        grid_connected = float(operating[external].mean()) if len(external) else 0.
        line_open = sum(e.kind == "line_trip" and e.event_id in active for e in getattr(plant, "switch_events", ()))
        context = np.r_[context, operating.mean(), line_open/plant.circuit.nl, grid_connected].astype(np.float32)
    return context


class ModelingState:
    """Stateful observation/reward builder, shared by training and frozen policy."""
    def __init__(self, backend: ElectricalBackend, config: ModelingConfig, time_scale_s: float | None = None, monitor_task: TaskSpec | None = None):
        self.backend, self.config = backend, config
        self.monitor_task = monitor_task or backend.scenario.task
        self.time_scale_s = time_scale_s or backend.scenario.task.end_s
        self.reward_function = PotentialReward(config.gamma, config.potential_scale, config.failure_penalty)
        self.reset()

    def reset(self) -> None:
        self.history = TaskHistory(getattr(self.backend, "n_sources", self.backend.n_agents), self.monitor_task,
                                   self.backend.scenario.decision_s, self.config.deviation_window_s)
        self.last_time: float | None = None
        self.previous_signals: dict | None = None
        # d at t uses excess in the deviation window; each excess uses the
        # confirmation window. delta_d also needs the preceding decision.
        self.raw_window_s = (self.monitor_task.confirmation_s+self.config.deviation_window_s
                             +self.backend.scenario.decision_s)
        self.raw_capacity = math.ceil(self.raw_window_s/self.backend.scenario.decision_s)+2
        self.raw_history: deque[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = deque()

    def observe(self, signals: dict, command: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        now = float(signals["time"][0])
        if self.last_time != now:
            self.history.push(signals)
            self.last_time = now
            if self.config.information_mode == "common_causal":
                self.raw_history.append((now, signals["frequency"][0].copy(), signals["theta"][0].copy(), signals["active_agents"][0].copy()))
                while self.raw_history and self.raw_history[0][0] < now-self.raw_window_s-1e-9:
                    self.raw_history.popleft()
        f, theta = signals["frequency"], signals["theta"]
        controls = getattr(self.backend, "control_indices", np.arange(self.backend.n_agents))
        all_commands = np.zeros((*f.shape, 2))
        all_commands[:, controls] = command
        live = signals.get("active_agents", np.ones_like(f, bool))
        count = live.sum(axis=1, keepdims=True)
        phase = theta-(theta*live).sum(axis=1, keepdims=True)/count
        time = signals["time"][:, None]
        physical = np.stack([(f-60)/2, (f-(f*live).sum(axis=1, keepdims=True)/count)/.1,
                             np.sin(phase), np.cos(phase), signals["power"]/1e9,
                             signals["source_voltage"]/getattr(self.backend, "voltage_base_v", 22000), all_commands[..., 0], all_commands[..., 1],
                             np.broadcast_to(time/self.time_scale_s, f.shape),
                             np.broadcast_to((self.time_scale_s-time)/self.time_scale_s, f.shape)], axis=-1)
        physical = np.where(live[..., None], physical, 0.)
        identity = np.broadcast_to(np.eye(self.backend.n_agents), (1, self.backend.n_agents, self.backend.n_agents))
        obs = np.concatenate([physical[:, controls], identity], axis=-1)
        state = physical.reshape(1, -1)
        if self.config.information_mode == "common_causal":
            common = self.common_information(signals)
            summary = (np.array([self.history.d, self.history.delta_d]) if self.config.observation == "stab"
                       else np.zeros(2))
            context = np.r_[common, summary].astype(np.float32)
            obs = np.concatenate([obs, np.broadcast_to(context, (1, self.backend.n_agents, len(context)))], axis=-1)
            state = np.concatenate([state, context[None]], axis=-1)
        elif self.config.observation == "stab":
            context = np.r_[current_context(self.backend, self.config.context_version), self.history.d, self.history.delta_d].astype(np.float32)
            obs = np.concatenate([obs, np.broadcast_to(context, (1, self.backend.n_agents, len(context)))], axis=-1)
            state = np.concatenate([state, context[None]], axis=-1)
        return obs.astype(np.float32), state.astype(np.float32)

    def common_information(self, signals: dict) -> np.ndarray:
        """Same causal source history and current context for every profile.

        The first two columns distinguish real samples from left padding and
        encode their ages. Full operating-source f/theta histories make the
        STAB summaries deterministic functions of a common available dataset.
        """
        if len(self.raw_history) > self.raw_capacity:
            raise ValueError("Common history exceeds registered decision sampling capacity")
        n = self.history.n
        live = signals["active_agents"][0]
        reference = int(np.flatnonzero(live)[0])
        values = np.zeros((self.raw_capacity, 2+3*n), dtype=np.float64)
        now = float(signals["time"][0])
        for row, (time, f, theta, active) in zip(values[-len(self.raw_history):], self.raw_history):
            row[0], row[1] = 1., (time-now)/self.raw_window_s
            row[2:2+n] = (f-self.history.task.reference_hz)/2
            row[2+n:2+2*n] = (theta-theta[reference])/(2*np.pi)
            row[2+2*n:] = active
        return np.r_[values.reshape(-1), live.astype(float),
                     current_context(self.backend, self.config.context_version)]

    def reward(self, previous: dict, successor: dict, before_d: float,
               before_normal: bool, terminated: bool, failure: bool) -> np.ndarray:
        if self.config.reward == "tracking":
            return (kang_reward(kang_observation(successor, previous), active_agents=successor.get("active_agents"))
                    -self.config.failure_penalty*failure).astype(np.float32)
        dt = float(successor["time"][0]-previous["time"][0])
        return self.reward_function(np.array([before_d]), np.array([self.history.d]),
                                    np.array([not before_normal]), dt,
                                    np.array([terminated]), np.array([failure])).astype(np.float32)

    def metadata(self) -> dict:
        return dict(config=asdict(self.config), time_scale_s=self.time_scale_s, monitor_task=asdict(self.monitor_task),
                    regulated_variable="max_threshold_normalized_task_components",
                    context="ideal_current_equipment_command_monitor_no_future_schedule",
                    deviation_units="threshold_normalized", deviation_delta="per_observation_step",
                    information_scope=("common_full_source_causal_history_current_context" if self.config.information_mode == "common_causal"
                                       else "legacy_profile_specific_features"),
                    common_history_s=self.raw_window_s if self.config.information_mode == "common_causal" else None,
                    common_history_samples=self.raw_capacity if self.config.information_mode == "common_causal" else None,
                    summary_slots="d_delta_d_for_stab_zero_for_base" if self.config.information_mode == "common_causal" else None)
