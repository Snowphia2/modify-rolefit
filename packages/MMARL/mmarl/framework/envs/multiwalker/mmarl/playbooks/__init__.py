"""
MultiWalker Playbook 配置

提供 MultiWalker 相关的 Playbook 类和 Params。
"""

from mmarl.framework.core.env.plugins.core.playbooks import PLAYBOOK_REGISTRY
from mmarl.framework.envs.multiwalker.mmarl.playbooks.base_playbook import (
    MultiWalkerBasePlaybook,
)
from mmarl.framework.envs.multiwalker.mmarl.playbooks.speed_test_playbook import (
    SpeedTestPlaybook,
    SpeedTestParams,
)
from mmarl.framework.envs.multiwalker.mmarl.playbooks.friction_test_playbook import (
    FrictionTestPlaybook,
    FrictionTestParams,
)
from mmarl.framework.envs.multiwalker.mmarl.playbooks.package_mass_test_playbook import (
    PackageMassTestPlaybook,
    PackageMassTestParams,
)
from mmarl.framework.envs.multiwalker.mmarl.playbooks.walker_paralyze_playbook import (
    WalkerParalyzePlaybook,
    WalkerParalyzeTestParams,
)
from mmarl.framework.envs.multiwalker.mmarl.playbooks.combined_stress_test_playbook import (
    CombinedStressTestPlaybook,
    CombinedStressTestParams,
)
from mmarl.framework.envs.multiwalker.mmarl.playbooks.uphill_playbook import (
    UphillPlaybook,
    UphillParams,
)

# ==============================================
# 【注册 MultiWalker Playbooks】
# ==============================================

PLAYBOOK_REGISTRY["multiwalker.uphill"] = UphillPlaybook
PLAYBOOK_REGISTRY["multiwalker.friction_test"] = FrictionTestPlaybook
PLAYBOOK_REGISTRY["multiwalker.speed_test"] = SpeedTestPlaybook
PLAYBOOK_REGISTRY["multiwalker.package_mass_test"] = PackageMassTestPlaybook
PLAYBOOK_REGISTRY["multiwalker.walker_paralyze"] = WalkerParalyzePlaybook
PLAYBOOK_REGISTRY["multiwalker.combined_stress_test"] = CombinedStressTestPlaybook

__all__ = [
    "MultiWalkerBasePlaybook",
    "SpeedTestPlaybook",
    "SpeedTestParams",
    "FrictionTestPlaybook",
    "FrictionTestParams",
    "PackageMassTestPlaybook",
    "PackageMassTestParams",
    "WalkerParalyzePlaybook",
    "WalkerParalyzeTestParams",
    "CombinedStressTestPlaybook",
    "CombinedStressTestParams",
    "UphillPlaybook",
    "UphillParams",
]
