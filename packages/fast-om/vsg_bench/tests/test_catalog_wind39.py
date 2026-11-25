from vsg_bench.catalog_wind39 import wind39_suite
from vsg_bench.suite import assert_disjoint


def test_wind39_preparation_catalog_has_disjoint_8_5_12_registered_cases():
    suites=tuple(wind39_suite(s) for s in ('train','validation','test'));assert_disjoint(suites)
    assert [len(s.scenarios) for s in suites]==[8,5,12]
    for suite in suites:
        for scenario in suite.scenarios:
            assert scenario.map_id=='GRID39-Y8'
            assert scenario.initialization=='wind39_declared_pll_prepared'
            assert 'EnvPool_execution_adapter_available_full_numerical_suite_pending' in scenario.assumptions
