"""
================================================================
LLM Role —— HARL 内的"节点角色分类"基础设施
================================================================
给每个 agent (= 节点) 打一个受限角色标签集合：
    共享保留两套标签：
    - 旧四类：稳定节点 / 风险节点 / 恢复节点 / 源头节点
    - 当前统一三类：常规节点 / 支撑节点 / 问题节点

设计取舍：
- 放在 packages/HARL/harl/common/，与 *_llm_env 同包，零反向依赖
- 共享：Role 枚举、LLMConfig、build_client、ask_role
- 各环境 (sumo_llm/mapdn_llm/mw_llm) 自己构造 prompt 文本
================================================================
"""

from .core import (
    ALL_ROLE_LABELS,
    DEFAULT_ROLE_SET,
    LLMConfig,
    MW_THREE_ROLE_SET,
    Role,
    RoleAskResult,
    RolesBatchAskResult,
    ask_role,
    ask_roles_batch,
    build_client,
    load_llm_config,
    parse_role_text,
)
from .stage_switch import (
    ALL_SWITCH_STAGE_LABELS,
    StageSwitchAskResult,
    SwitchStage,
    ask_stage_switch,
    parse_switch_stage_text,
)

__all__ = [
    "ALL_ROLE_LABELS",
    "DEFAULT_ROLE_SET",
    "LLMConfig",
    "MW_THREE_ROLE_SET",
    "Role",
    "RoleAskResult",
    "RolesBatchAskResult",
    "ask_role",
    "ask_roles_batch",
    "build_client",
    "load_llm_config",
    "parse_role_text",
    "ALL_SWITCH_STAGE_LABELS",
    "StageSwitchAskResult",
    "SwitchStage",
    "ask_stage_switch",
    "parse_switch_stage_text",
]
