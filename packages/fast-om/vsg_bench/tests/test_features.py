import numpy as np
import pytest

from vsg_bench.features import PotentialReward, kang_reward, yang_reward


def test_kang_piecewise_boundaries_and_team_reward():
    obs = np.array([[[60.05, 0, 0], [60.25, 1, 0]]])
    assert kang_reward(obs)[0] == pytest.approx(-100*.05**2-1500*.25**2-5)


def test_yang_uses_neighbor_mean_not_global_and_mean_offsets_not_local():
    f = np.array([[0., 0., 10.]])
    graph = np.zeros((3, 3))
    graph[0, 1] = graph[1, 0] = 1
    offsets = np.array([[[1., 0.], [-1., 0.], [0., 0.]]])
    np.testing.assert_array_equal(yang_reward(f, graph, offsets), 0)


def test_terminal_potential_telescopes_and_counts_physical_time():
    reward = PotentialReward(gamma=1.)
    deviations = np.array([1., .5, 0.])
    values = []
    for k in range(2):
        values.append(reward(deviations[k:k+1], deviations[k+1:k+2], np.array([True]),
                             .1, np.array([k == 1]), np.array([False]))[0])
    assert sum(values) == pytest.approx(-.2-reward.potential(deviations[:1])[0])


def test_zero_disturbance_has_zero_abnormal_time():
    from vsg_bench.metrics import Trace, score
    from vsg_bench.specs import TaskSpec
    t = np.linspace(0, 4, 401)
    f = np.full((401, 2), 60.)
    result = score(Trace(t, f, np.zeros_like(f), np.zeros_like(f)), TaskSpec(end_s=4))
    assert result["abnormal_time_s"] == 0
    assert result["settled_time_s"] == 0
