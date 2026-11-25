"""
算法标识符枚举：使用多字段 Enum 直接引用 Runner 类

设计原则：
- value 字段保持与 HARL 旧世界的 algo_name 字符串兼容
- runner_cls 字段直接引用 HARL 的 runner 类，避免通过 registry 查找
- 这样可以在编写时获得类型检查能力，避免字符串拼写错误
"""

from enum import Enum
from typing import Type, TYPE_CHECKING

if TYPE_CHECKING:
    pass


class AlgoId(str, Enum):
    """
    算法标识符枚举

    每个枚举项包含：
    - value: HARL 旧世界的 algo_name 字符串，用于兼容
    - runner_cls: HARL runner 类，直接引用而非通过 registry 查找

    使用示例：
        >>> algo_id = AlgoId.MAPPO
        >>> algo_name = algo_id.harl_name  # 获取 HARL 兼容字符串
        >>> runner = algo_id.runner_cls(harl_cfg, ...)  # 直接使用类引用
    """

    # ==============================================
    # HA (Hybrid Agent) On-Policy 算法
    # ==============================================
    HAPPO = ("happo", "OnPolicyHARunner")
    HATRPO = ("hatrpo", "OnPolicyHARunner")
    HAA2C = ("haa2c", "OnPolicyHARunner")

    # ==============================================
    # HA Off-Policy 算法
    # ==============================================
    HADDPG = ("haddpg", "OffPolicyHARunner")
    HATD3 = ("hatd3", "OffPolicyHARunner")
    HASAC = ("hasac", "OffPolicyHARunner")
    HAD3QN = ("had3qn", "OffPolicyHARunner")

    # ==============================================
    # MA (Multi-Agent) Off-Policy 算法
    # ==============================================
    MADDPG = ("maddpg", "OffPolicyMARunner")
    MATD3 = ("matd3", "OffPolicyMARunner")

    # ==============================================
    # MA On-Policy 算法
    # ==============================================
    MAPPO = ("mappo", "OnPolicyMARunner")

    _runner_cls_name: str

    def __new__(cls, harl_name: str, runner_cls_name: str):
        """
        构造多字段枚举项

        :param harl_name: HARL 旧世界的 algo_name 字符串
        :param runner_cls_name: Runner 类名（字符串，用于延迟导入）
        """
        obj = str.__new__(cls, harl_name)
        obj._value_ = harl_name
        obj._runner_cls_name = runner_cls_name
        obj._runner_cls: Type | None = None
        return obj

    @property
    def harl_name(self) -> str:
        """
        获取 HARL 兼容的算法名称字符串

        :return: 算法名称字符串
        """
        return self.value

    @property
    def runner_cls(self) -> Type:
        """
        获取 Runner 类（延迟导入以避免循环依赖）

        :return: Runner 类
        """
        if self._runner_cls is None:
            # 延迟导入 HARL runner 类
            if self._runner_cls_name == "OnPolicyHARunner":
                from harl.runners.on_policy_ha_runner import OnPolicyHARunner

                self._runner_cls = OnPolicyHARunner
            elif self._runner_cls_name == "OnPolicyMARunner":
                from harl.runners.on_policy_ma_runner import OnPolicyMARunner

                self._runner_cls = OnPolicyMARunner
            elif self._runner_cls_name == "OffPolicyHARunner":
                from harl.runners.off_policy_ha_runner import OffPolicyHARunner

                self._runner_cls = OffPolicyHARunner
            elif self._runner_cls_name == "OffPolicyMARunner":
                from harl.runners.off_policy_ma_runner import OffPolicyMARunner

                self._runner_cls = OffPolicyMARunner
            else:
                raise ValueError(f"Unknown runner class name: {self._runner_cls_name}")
        return self._runner_cls
