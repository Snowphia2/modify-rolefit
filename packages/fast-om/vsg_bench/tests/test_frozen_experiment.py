import json
from pathlib import Path
import pytest
from vsg_bench.tools.frozen_experiment import run


def test_actual_frozen_execution_resume_and_runtime_tamper_rejection(tmp_path):
    root=Path(__file__).resolve().parents[1]/'configs/experiments'
    raw=json.loads((root/'33_parallel_envpool_execution_v1.json').read_text())
    for name in ('train_source','validation','test'):raw[name]=str((root/raw[name]).resolve())
    raw['seeds']=[7];raw['methods']={'mappo_stab':raw['methods']['mappo_stab']}
    plan=tmp_path/'plan.json';plan.write_text(json.dumps(raw))
    output=tmp_path/'frozen'
    result=run(plan,output)
    assert (output/'runtime/openmodelica_vsg/data/extracted/topology.json').is_file()
    assert result['all_requested_seed_runs_scored'] and result['performance_claim_scope']=='execution_only'
    ledger=(output/'run/ledger.json').read_bytes()
    assert run(plan,output,resume=True)==result
    assert (output/'run/ledger.json').read_bytes()==ledger
    source=output/'runtime/vsg_bench/features.py';original=source.read_bytes()
    source.write_bytes(original+b'\n# altered runtime\n')
    try:
        with pytest.raises(ValueError,match='runtime changed'):run(plan,output,resume=True)
    finally:source.write_bytes(original)
