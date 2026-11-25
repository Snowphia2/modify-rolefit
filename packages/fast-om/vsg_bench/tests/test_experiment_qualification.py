from dataclasses import replace
import json
from pathlib import Path
import pytest
from vsg_bench.experiment import ExperimentPlan
from vsg_bench.suite import Suite


def test_numerical_evidence_requires_exact_split_precision_and_complete_coverage(tmp_path, monkeypatch):
    root=Path(__file__).resolve().parents[1]/'configs/experiments'
    plan=ExperimentPlan.read(root/'33_parallel_envpool_execution_v1.json')
    suites=tuple(Suite.read(p) for p in (plan.train_source,plan.validation,plan.test))
    group=tmp_path/'evidence';group.mkdir()
    for name in ('qualification.json','qualification_report.json','ledger.json'):
        (group/name).write_text('{}')
    plan=replace(plan,numerical_qualifications=(group,))
    import vsg_bench.qualify as qualification
    # The qualifier validates its ledger independently. Exercise the consumer's
    # additional coverage contract, including a physically identical wrong split.
    monkeypatch.setattr(qualification,'load_qualified_suites',lambda path:suites)
    resolved,*_=plan.resolve()
    evidence=resolved['fixed_controller_numerical_evidence']
    assert evidence['complete'] and evidence['qualified_cases']==3
    assert 'arbitrary_learned_action_trajectories' in evidence['exclusions']
    bad_cases=(suites[:2],
        (suites[0],suites[1],replace(suites[2],split='validation')),
        (suites[0],suites[1],replace(suites[2],scenarios=(replace(suites[2].scenarios[0],integration_s=.000025),))))
    for bad in bad_cases:
        monkeypatch.setattr(qualification,'load_qualified_suites',lambda path,bad=bad:bad)
        with pytest.raises(ValueError,match='exact experiment splits'):plan.resolve()
    with pytest.raises(ValueError,match='Duplicate'):
        replace(plan,numerical_qualifications=(group,group)).resolve()


def test_plan_read_resolves_evidence_paths_and_invalid_evidence_blocks_registration(tmp_path):
    root=Path(__file__).resolve().parents[1]/'configs/experiments'
    raw=json.loads((root/'33_parallel_envpool_execution_v1.json').read_text())
    for field in ('train_source','validation','test'):raw[field]=str((root/raw[field]).resolve())
    raw['numerical_qualifications']=['missing']
    path=tmp_path/'plan.json';path.write_text(json.dumps(raw))
    plan=ExperimentPlan.read(path)
    assert plan.numerical_qualifications==(tmp_path/'missing',)
    with pytest.raises(FileNotFoundError):plan.resolve()
