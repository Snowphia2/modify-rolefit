"""统计函数正确性测试"""

from mmarl.framework.core.env.plugins.core.metrics.statistics import (
    frequency_distribution_dicts,
    frequency_larger_than_dicts,
    frequency_larger_than_percentage_dicts,
    statistics_dicts,
)


def test_frequency_distribution_dicts():
    data = [1.0, 1.5, 2.1, 3.9]
    result = frequency_distribution_dicts(data, "v", start_at=0, end_at=4, step=2)

    assert result["v_[0-2]"] == 2
    assert result["v_[2-4]"] == 2


def test_frequency_larger_than_dicts():
    data = [1, 2, 3]
    result = frequency_larger_than_dicts(data, "x", start_at=1, end_at=4, step=1)

    assert result["x > 1"] == 3
    assert result["x > 2"] == 2
    assert result["x > 3"] == 1


def test_frequency_larger_than_percentage_dicts():
    data = [1, 2, 3]
    result = frequency_larger_than_percentage_dicts(data, "x", start_at=1, end_at=4, step=1)

    assert result["x > 1 %"] == 100.0
    assert result["x > 2 %"] == 66.66666666666666


def test_statistics_dicts_basic():
    data = [1.0, 2.0, 3.0]
    result = statistics_dicts(data, "metric", choices=["cnt", "avg", "sum"])

    assert result["metric_cnt"] == 3
    assert result["metric_avg"] == 2.0
    assert result["metric_sum"] == 6.0
