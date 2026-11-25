"""恢复时间统计的持续窗口和右删失检查。"""

from analyze_ingolstadt21_disturbance_study import recovery_time


def trajectories(values: list[float]) -> list[dict[str, float]]:
    return [dict(time_s=57610+i*10, running=value, pending=0) for i, value in enumerate(values)]


def test_recovery_requires_sustained_interval() -> None:
    normal = trajectories([100.]*30)
    # 容差10辆；一次短暂回落不算恢复，随后持续12点才算。
    disturbed = trajectories([130.]*5 + [105.] + [130.]*3 + [105.]*21)
    assert recovery_time(disturbed, normal, 50) == 50


def test_unrecovered_and_short_tail_are_censored() -> None:
    normal = trajectories([100.]*20)
    assert recovery_time(trajectories([130.]*20), normal, 50) is None
    assert recovery_time(trajectories([130.]*10 + [100.]*10), normal, 50) is None
