"""Import protocol fixtures; actual circuit evidence is retained in probe outputs."""
import json
import pytest
from vsg_bench.controllers import FixedController
from vsg_bench.specs import ScenarioSpec,TaskSpec
from vsg_bench.tools.import_native_reference import import_reference


def base(tmp_path,map_id):
    ref=tmp_path/'reference';ref.mkdir();(ref/'build').mkdir()
    spec=ScenarioSpec('reference',map_id,task=TaskSpec(end_s=.02,confirmation_s=.01))
    (ref/'scenario.json').write_text(json.dumps(spec.to_dict()))
    (ref/'result.json').write_text(json.dumps(dict(controller=vars(FixedController()))))
    return spec,ref


def test_changed33_equations_cannot_import_or_create_output(tmp_path,monkeypatch):
    from vsg_bench import native33
    spec,ref=base(tmp_path,'GRID33-K2')
    monkeypatch.setattr(native33,'generate_reference',lambda *args:('new_equations',None))
    (ref/'build/Network.mo').write_text('old_equations')
    with pytest.raises(ValueError,match='equations differ'):import_reference(spec,tmp_path/'imported',ref)
    assert not (tmp_path/'imported').exists()


def test_changed118_supporting_component_cannot_import(tmp_path,monkeypatch):
    from vsg_bench import native118
    spec,ref=base(tmp_path,'GRID118-A54')
    grid=tmp_path/'grid';(grid/'modelica').mkdir(parents=True)
    (grid/'modelica/Components.mo').write_text('within VSG118;\nnew_component')
    monkeypatch.setattr(native118,'GRID_ROOT',grid)
    monkeypatch.setattr(native118,'generate_reference',lambda *args:('same_network',None))
    (ref/'build/Network.mo').write_text('same_network')
    (ref/'build/Components.mo').write_text('within VSGGridBench;\nold_component')
    with pytest.raises(ValueError,match='Components.mo'):import_reference(spec,tmp_path/'imported',ref)
    assert not (tmp_path/'imported').exists()
