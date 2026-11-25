import copy
import hashlib
import json
from dataclasses import replace
import pytest
from vsg_bench.fmu118 import validate_manifest_scenario
from vsg_bench.specs import ScenarioSpec, EventSpec, TaskSpec


def test_old_export_defaults_are_normalized_only_after_recorded_hash_is_verified():
    spec = ScenarioSpec('old', 'GRID118-A54', (EventSpec('load', 'load_z', 59, .2, .4, 10),),
                        TaskSpec(end_s=1, confirmation_s=.2))
    raw = spec.to_dict()
    raw['events'][0].pop('open_resistance_ohm')
    physical = copy.deepcopy(raw)
    for field in ('scenario_id', 'provenance', 'assumptions', 'integration_s', 'decision_s'):
        physical.pop(field)
    metadata = dict(scenario=raw, physical_sha256=hashlib.sha256(json.dumps(physical, sort_keys=True).encode()).hexdigest())
    validate_manifest_scenario(spec, metadata)
    with pytest.raises(ValueError, match='physical scenario differs'):
        validate_manifest_scenario(replace(spec, events=(replace(spec.events[0], amplitude=11),)), metadata)
    metadata['scenario']['events'][0]['amplitude'] = 11
    with pytest.raises(ValueError, match='manifest scenario hash differs'):
        validate_manifest_scenario(spec, metadata)
