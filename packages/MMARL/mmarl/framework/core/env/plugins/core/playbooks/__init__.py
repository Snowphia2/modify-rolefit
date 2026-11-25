"""
Playbook 相关抽象

导出 BasePlaybook、PlaybookSpec、PLAYBOOK_REGISTRY 和参数配置基类。
"""

from mmarl.framework.core.env.plugins.core.playbooks.base_playbook import (
    BasePlaybook,
    PlaybookSpec,
    PLAYBOOK_REGISTRY,
    BasePlaybookParams,
)

__all__ = [
    "BasePlaybook",
    "PlaybookSpec",
    "PLAYBOOK_REGISTRY",
    "BasePlaybookParams",
]
