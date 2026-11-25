"""Mock-plant checks for the ten-VSG environment; no simulator is started."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from openmodelica_vsg.marl.env import EnvConfig, VSGVectorEnv


State = dict[str, np.ndarray]


class MockPlant:
    def __init__(self, fractions: tuple[float, ...] = (3.0,)) -> None:
        self.fractions = np.asarray(fractions, dtype=float)
        self.n_envs = len(fractions)
        self.state: State = {
            "frequency": np.full((self.n_envs, 10), 60.0),
            "theta": np.zeros((self.n_envs, 10)),
            "voltage": np.full((self.n_envs, 39), 330_000.0),
            "power": np.zeros((self.n_envs, 10)),
            "time": np.full(self.n_envs, 20.0),
        }
        self.updates: list[Callable[[State], None]] = []
        self.applied: list[tuple[np.ndarray, np.ndarray]] = []

    def observe(self) -> State:
        return {key: value.copy() for key, value in self.state.items()}

    def reset(self, indices: np.ndarray) -> None:
        self.state["frequency"][indices] = 60.0
        self.state["theta"][indices] = 0.0
        self.state["voltage"][indices] = 330_000.0
        self.state["power"][indices] = 0.0
        self.state["time"][indices] = 20.0

    def step(self, inertia: np.ndarray, damping: np.ndarray) -> State:
        self.applied.append((inertia.copy(), damping.copy()))
        if self.updates:
            self.updates.pop(0)(self.state)
        return self.observe()


def _zero_action(plant: MockPlant) -> np.ndarray:
    return np.zeros((plant.n_envs, 10, 2), dtype=float)


def test_action_mapping_bounds_and_observation_dimensions() -> None:
    plant = MockPlant((3.0, 4.0, 5.0))
    env = VSGVectorEnv(plant)
    obs, global_state = env.reset()
    assert obs.shape == (3, 10, 28)
    assert global_state.shape == (3, 321)
    assert np.isfinite(obs).all() and np.isfinite(global_state).all()

    actions = _zero_action(plant)
    actions[0, 0] = [10.0, -10.0]
    actions[1, 4] = [-1.0, 1.0]
    env.step(actions)
    inertia, damping = plant.applied[-1]
    assert inertia[0, 0] == pytest.approx(0.02 * 4**0.2)
    assert damping[0, 0] == pytest.approx(0.2 * 4**-0.2)
    assert inertia[1, 4] == pytest.approx(0.02 * 4**-0.2)
    assert damping[1, 4] == pytest.approx(0.2 * 4**0.2)
    assert np.all((inertia >= 0.005) & (inertia <= 0.08))
    assert np.all((damping >= 0.05) & (damping <= 0.8))
    assert len(plant.applied) == 1


def test_pole_slip_terminates_with_worst_case_tail_at_500_percent() -> None:
    plant = MockPlant((5.0,))
    cfg = EnvConfig(horizon_s=0.03, decision_dt=0.01, gamma=0.5)
    env = VSGVectorEnv(plant, cfg)
    env.reset()
    plant.updates.append(lambda state: state["theta"].__setitem__((0, 3), 2*np.pi))
    obs, global_state, reward, terminated, truncated, info = env.step(_zero_action(plant))
    assert terminated.tolist() == [True]
    assert truncated.tolist() == [False]
    assert reward[0] == pytest.approx(-(1 + 0.5 + 0.25))
    assert info["episodes"][0]["reason"] == "pole_slip"
    assert info["episodes"][0]["fraction"] == 5.0
    assert obs.shape == (1, 10, 28) and global_state.shape == (1, 321)
    with pytest.raises(RuntimeError):
        env.step(_zero_action(plant))


def test_sustained_frequency_spread_terminates_after_hold() -> None:
    plant = MockPlant()
    cfg = EnvConfig(max_spread_hz=0.5, failure_hold_s=0.02)
    env = VSGVectorEnv(plant, cfg)
    env.reset()
    plant.updates.append(lambda state: state["frequency"].__setitem__((0, 1), 61.0))
    _, _, _, terminated, _, _ = env.step(_zero_action(plant))
    assert not terminated[0]
    _, _, _, terminated, _, info = env.step(_zero_action(plant))
    assert terminated[0]
    assert info["episodes"][0]["reason"] == "sustained_oscillation_or_low_voltage"


def test_sustained_low_voltage_terminates_after_hold() -> None:
    plant = MockPlant()
    cfg = EnvConfig(failure_hold_s=0.02)
    env = VSGVectorEnv(plant, cfg)
    env.reset()
    plant.updates.append(lambda state: state["voltage"].__setitem__((0, 8), 30_000.0))
    assert not env.step(_zero_action(plant))[3][0]
    _, _, _, terminated, _, info = env.step(_zero_action(plant))
    assert terminated[0]
    assert info["episodes"][0]["reason"] == "sustained_oscillation_or_low_voltage"


def test_nonfinite_plant_output_is_finite_terminal_transition() -> None:
    plant = MockPlant()
    env = VSGVectorEnv(plant)
    env.reset()
    plant.updates.append(lambda state: state["voltage"].__setitem__((0, 2), np.nan))
    obs, global_state, reward, terminated, _, info = env.step(_zero_action(plant))
    assert terminated[0] and info["invalid_transition"][0]
    assert info["episodes"][0]["reason"] == "nonfinite"
    assert reward[0] < -1.0
    assert np.isfinite(obs).all() and np.isfinite(global_state).all()


def test_reset_clears_failure_and_gd_history_between_episodes() -> None:
    plant = MockPlant((5.0,))
    env = VSGVectorEnv(plant)
    env.reset()
    plant.updates.append(lambda state: state["theta"].__setitem__((0, 3), 2*np.pi))
    env.step(_zero_action(plant))
    env.reset([0])
    assert env.counter[0] == 0
    assert env.hold[0] == 0.0
    assert not env._done[0]
    _, _, reward, terminated, truncated, info = env.step(_zero_action(plant))
    assert not terminated[0] and not truncated[0]
    assert reward[0] == 0.0
    assert info["angle_excursion_rad"][0] == 0.0


def test_frequency_limit_terminates_without_hold() -> None:
    plant = MockPlant()
    env = VSGVectorEnv(plant)
    env.reset()
    plant.updates.append(lambda state: state["frequency"].__setitem__((0, 2), 64.0))
    _, _, _, terminated, _, info = env.step(_zero_action(plant))
    assert terminated[0]
    assert info["episodes"][0]["reason"] == "frequency_limit"


def test_partial_reset_does_not_reset_other_slot() -> None:
    plant = MockPlant((3.0, 5.0))
    env = VSGVectorEnv(plant)
    env.reset()
    plant.updates.append(lambda state: state["theta"].__setitem__((0, 3), 2*np.pi))
    _, _, _, terminated, _, _ = env.step(_zero_action(plant))
    assert terminated.tolist() == [True, False]
    assert env.counter.tolist() == [1, 1]
    env.reset([0])
    assert env.counter.tolist() == [0, 1]
    assert env._done.tolist() == [False, False]
    assert env.fractions.tolist() == [3.0, 5.0]
