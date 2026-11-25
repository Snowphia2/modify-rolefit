"""可视化工具测试"""

from pathlib import Path

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")



def test_time_series_plotter_outputs_file(tmp_path: Path):
    import mmarl.framework.core.runtime.plugins.optional.visualization  # noqa: F401

    from mmarl.framework.core.runtime.plugins.optional.visualization.time_series_plotter import (
        TimeSeriesPlotter,
        PlotConfig,
    )

    plotter = TimeSeriesPlotter(PlotConfig(show_std=False))
    data = {0: 1.0, 1: 2.0, 2: 3.0}
    output = tmp_path / "plot.png"

    plotter.plot_time_series(
        time_series_data=data,
        title="t",
        ylabel="v",
        output_path=output,
    )

    assert output.exists()


def test_steady_state_analyzer_recovery_step():
    from mmarl.framework.core.runtime.plugins.optional.visualization.steady_state_analyzer import (
        SteadyStateAnalyzer,
        SteadyStateConfig,
    )

    analyzer = SteadyStateAnalyzer(
        SteadyStateConfig(window_size=2, velocity_threshold=0.2, variance_threshold=0.01, min_stable_steps=2)
    )

    series = {0: 1.0, 1: 0.5, 2: 0.1, 3: 0.1, 4: 0.1}
    step = analyzer.find_recovery_step(series, trigger_step=1)
    assert step is not None
