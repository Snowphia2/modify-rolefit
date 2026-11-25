import pytest
from vsg_bench.fmu_mixed import generate,validate_export_source,native_clock_step
from vsg_bench.experiment import digest
from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec


@pytest.mark.parametrize('family,initialization,trip',[
    ('GRID9-G4','declared_limits_prepared',4),('GRID39-K5','declared_limits_prepared',4),
    ('WEAKGRID-Y4','scr2_xr10',3)])
def test_feedback_fmu_inputs_cover_only_vsg_explicit_acceleration_and_retirement(family,initialization,trip):
    spec=ScenarioSpec('fmu_structure',family,(EventSpec('trip','source_trip',trip,.02),),
        TaskSpec(end_s=.1,confirmation_s=.02),integration_s=.000025,initialization=initialization)
    source,c=generate(spec)
    assert 'replay.' not in source and 'CombiTimeTable' not in source
    assert f'input Real commandM[{len(c.control_indices)}]' in source
    for slot,index in enumerate(c.control_indices):
        line=next(line for line in source.splitlines() if f'der(deltaOmega[{index+1}])=' in line)
        assert f'commandM[{slot+1}]' in line and f'commandD[{slot+1}]' in line
        assert line.startswith('  der(deltaOmega')
        if c.gen_buses[index]==trip-1:assert 'if time>=0.02 then' in line
    for index in c.sg_indices:
        line=next(line for line in source.splitlines() if f'der(deltaOmega[{index+1}])=' in line)
        assert 'commandM' not in line and 'mechanicalPower' in line
    for index in c.external_indices:assert f'  der(deltaOmega[{index+1}])=0;' in source


def test_feedback_reference_rejects_changed_source_and_current_equation_drift(tmp_path,monkeypatch):
    spec=ScenarioSpec('source_contract','GRID9-G4',(),TaskSpec(end_s=.1,confirmation_s=.02),
        initialization='declared_limits_prepared')
    source,c=generate(spec)
    model=tmp_path/'Network.mo';model.write_text(source)
    metadata=dict(scenario=spec.to_dict(),model_sha256=digest(model))
    validate_export_source(tmp_path,metadata)
    model.write_text(source+'\n// altered archive\n')
    with pytest.raises(ValueError,match='archived Modelica source changed'):
        validate_export_source(tmp_path,metadata)
    model.write_text(source)
    monkeypatch.setattr('vsg_bench.fmu_mixed.generate',lambda unused:(source+'\n// new equations\n',c))
    with pytest.raises(ValueError,match='equations differ'):
        validate_export_source(tmp_path,metadata)


def test_native_contact_clock_communication_preserves_maximum_and_crosses_roundoff():
    assert native_clock_step(2.,.0001,[float('inf')])==.0001
    assert native_clock_step(2.,.0001,[1.9])==.0001
    assert native_clock_step(2.,.0001,[2.00005])==pytest.approx(.000050001,abs=1e-12)
    assert native_clock_step(2.,.0001,[2.+1e-12])==pytest.approx(1.001e-9,abs=1e-12)
    assert native_clock_step(2.,.0001,[2.-1e-12])==1e-9
