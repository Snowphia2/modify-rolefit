"""Reuse guard fixture; no claim that this synthetic input ran a simulator."""
import json
import pytest
from vsg_bench.native_wind39 import generate
from vsg_bench.wind39 import Wind39Circuit
from vsg_bench.tools.frozen_wind_validation import import_reference


def test_import_rejects_changed_physical_model_before_copying_reference(tmp_path):
    reference=tmp_path/'reference';(reference/'build').mkdir(parents=True)
    (reference/'report.json').write_text(json.dumps(dict(integration_completed=True,horizon_s=.01,
        native_tolerance=1e-9,native_max_step_s=.0001)))
    (reference/'registration.json').write_text(json.dumps(dict(wind_exit_s=None,events=[])))
    source=generate(Wind39Circuit())
    (reference/'build/Network.mo').write_text(source+'\n// altered physical reference\n')
    output=tmp_path/'import'
    with pytest.raises(ValueError,match='Network.mo differs'):
        import_reference(reference,output,(),.01,1e-9,.0001)
    assert not output.exists()
