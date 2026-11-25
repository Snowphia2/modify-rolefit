"""path_utils 兼容性测试"""

import warnings

import mmarl.framework.core.runtime.plugins.core.path_utils  # noqa: F401

from mmarl.framework.core.runtime.plugins.core.path_utils.path_utils import generate_run_group
from mmarl.framework.core.configs.env_id import EnvId


def test_generate_run_group_deprecated_warning():
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        run_group = generate_run_group(EnvId.PETTINGZOO_MW)

    assert records
    assert "deprecated" in str(records[0].message).lower()
    assert run_group.endswith("-pettingzoo_mw")
