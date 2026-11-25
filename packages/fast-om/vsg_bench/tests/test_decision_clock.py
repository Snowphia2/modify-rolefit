"""Long decision-clock regression for the shared sparse mixed-grid integrator."""
import numpy as np
from vsg_bench.native_backend import native_backend
from vsg_bench.specs import ScenarioSpec,TaskSpec


def test_complete_45_second_decision_intervals_and_exact_snapshot_replay(tmp_path):
    s=ScenarioSpec('decision_clock','GRID9-G4',(),TaskSpec(end_s=45.,confirmation_s=2.),
        decision_s=.001,integration_s=.0001,initialization='declared_limits_prepared')
    b=native_backend(s,model_dir=tmp_path)
    try:
        b.reset();largest=0.
        for tick in range(45000):
            r=b.advance(b.baseline[None])
            largest=max(largest,abs(float(r['time'][0])-(tick+1)*.001))
            if tick==22499:
                saved=b.electrical_snapshot();expected=b.advance(b.baseline[None])
                b.restore_snapshot(saved);actual=b.advance(b.baseline[None])
                for key in expected:np.testing.assert_array_equal(expected[key],actual[key])
                b.restore_snapshot(saved)
        assert largest<2e-11
        assert abs(r['time'][0]-45.)<2e-11
    finally:b.close()
