from vsg_bench.catalog39 import original39_suite
from vsg_bench.suite import assert_disjoint


def test_original39_catalog_has_disjoint_registered_signed_load_fault_and_source_tasks():
    suites=tuple(original39_suite(split) for split in ('train','validation','test'))
    assert_disjoint(suites)
    assert [len(s.scenarios) for s in suites]==[8,5,12]
    for suite in suites:
        assert any(e.kind=='load_z' and e.amplitude<0 for s in suite.scenarios for e in s.events)
        assert any(e.kind=='three_phase_ground_fault' for s in suite.scenarios for e in s.events)
        assert any(e.kind=='source_power' for s in suite.scenarios for e in s.events)
        for spec in suite.scenarios:
            assert spec.initialization=='periodic_original39'
            assert spec.task.end_s==45. and spec.task.mode=='synchronize'
            assert max(t for e in spec.events for t in (e.on_s,e.off_s) if t is not None)<=7.
