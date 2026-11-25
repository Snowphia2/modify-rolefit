from dataclasses import replace
import numpy as np
import pytest

from vsg_bench.metrics import Trace, normal_mask
from vsg_bench.modeling import TaskHistory, current_context, WindowExtrema
from vsg_bench.specs import TaskSpec


def test_online_history_matches_offline_normal_region_and_respects_time():
    t = np.arange(0, .51, .01)
    rng = np.random.default_rng(7)
    f = 60+rng.normal(0, .002, (len(t), 4))
    f[10:20, 0] += .03
    theta = np.cumsum((f-60)*2*np.pi*.01, axis=0)
    task = TaskSpec(end_s=1, confirmation_s=.1)
    history = TaskHistory(4, task, .01, .1)
    expected = normal_mask(Trace(t, f, theta, np.zeros_like(f)), task)
    actual = []
    for k, now in enumerate(t):
        history.push(dict(time=np.array([now]), frequency=f[k:k+1], theta=theta[k:k+1]))
        actual.append(history.normal)
    np.testing.assert_array_equal(actual, expected)


def test_window_rms_does_not_cancel_opposite_excursions():
    task = TaskSpec(mode="rated_frequency", end_s=1, confirmation_s=.01, rated_error_hz=.1,
                    oscillation_hz=100, angle_change_deg=100)
    history = TaskHistory(2, task, .01, .1)
    for k, f in enumerate([60.2, 59.8]):
        history.push(dict(time=np.array([k*.01]), frequency=np.full((1, 2), f), theta=np.zeros((1, 2))))
    assert history.d == pytest.approx(1.)


@pytest.mark.parametrize("mode", ["synchronize", "rated_frequency", "survival"])
@pytest.mark.parametrize("n_agents", [2, 4])
def test_online_recovery_excludes_retired_sources_and_matches_offline(mode, n_agents):
    t = np.arange(0, .51, .01)
    f = np.full((len(t), n_agents), 60.)
    active = np.ones_like(f, bool)
    if n_agents > 1:
        f[5:, 0] = 62.
        active[12:, 0] = False
        f[23:29, 1] += .04
        active[40:, :-1] = False
    theta = np.cumsum((f-60)*2*np.pi*.01, axis=0)
    task = TaskSpec(mode=mode, end_s=1, confirmation_s=.1)
    expected = normal_mask(Trace(t, f, theta, np.zeros_like(f), active_agents=active), task)
    history = TaskHistory(n_agents, task, .01, .1)
    actual = []
    for k, now in enumerate(t):
        history.push(dict(time=np.array([now]), frequency=f[k:k+1],
                          theta=theta[k:k+1], active_agents=active[k:k+1]))
        actual.append(history.normal)
    np.testing.assert_array_equal(actual, expected)
    if n_agents > 1:
        assert actual[12]


def test_history_rejects_empty_operating_grid():
    history = TaskHistory(2, TaskSpec(end_s=1, confirmation_s=.1), .01, .1)
    with pytest.raises(ValueError, match="operating source"):
        history.push(dict(time=np.array([0.]), frequency=np.full((1, 2), 60.),
                          theta=np.zeros((1, 2)), active_agents=np.zeros((1, 2), bool)))


def test_context_cannot_reveal_future_fault_duration():
    class Plant:
        mask = np.array([0])
        active_events = set()
        power_events = ()
        duration = np.array([100])
    class Backend:
        plant = Plant()
    before = current_context(Backend())
    Backend.plant.duration[:] = 1
    np.testing.assert_array_equal(current_context(Backend()), before)
    Backend.plant.mask[:] = 7
    assert current_context(Backend())[-1] == 1


def test_window_rejects_duplicate_time_and_expires_old_extrema():
    window = WindowExtrema(1, 4, .1)
    window.push(0, np.array([10]))
    window.push(.1, np.array([0]))
    low, high = window.push(.2, np.array([1]))
    assert low[0] == 0 and high[0] == 1
    with pytest.raises(ValueError):
        window.push(.2, np.array([2]))
