from dataclasses import replace
import numpy as np
import pytest

from vsg_bench.sampling import ScenarioSampler
from vsg_bench.specs import EventSpec, ScenarioSpec, TaskSpec
from vsg_bench.suite import Suite


def test_training_rejects_validation_test_splits():
    s = ScenarioSpec("s", "GRID118-A54")
    for split in ("validation", "test"):
        with pytest.raises(ValueError, match="must not"):
            ScenarioSampler(Suite(split, split, (s,)), 7)


def test_sampler_reproducibility_and_distinct_actual_scenarios():
    a = ScenarioSpec("a", "GRID118-A54", task=TaskSpec(end_s=.02, confirmation_s=.01))
    b = replace(a, scenario_id="b", events=(EventSpec("source", "source_power", 69, .01, amplitude=-10),))
    suite = Suite("probe", "probe", (a, b))
    left, right = ScenarioSampler(suite, 7), ScenarioSampler(suite, 7)
    l = [left.next().scenario.scenario_id for _ in range(8)]
    r = [right.next().scenario.scenario_id for _ in range(8)]
    assert l == r and set(l) == {"a", "b"}
    assert left.digest == right.digest
