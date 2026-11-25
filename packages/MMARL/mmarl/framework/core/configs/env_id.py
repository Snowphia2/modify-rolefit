"""
环境标识符枚举：使用多字段 Enum 替代字符串 + dict 映射

设计原则：
- value 字段保持与 HARL 旧世界的 env_name 字符串兼容
- 通过 raw_env_cls 和 interface_factory 字段支持两种环境构造路径：
  1. 直接使用 HARL 原始环境类（raw_env_cls）
  2. 使用 MMARL interface 封装（interface_factory）
"""

from enum import Enum
from typing import Optional, Type, Any, TYPE_CHECKING

from mmarl.framework.core.env.interface_factory import BaseInterfaceFactory

if TYPE_CHECKING:
    from mmarl.framework.core.configs.configs import BaseEnvConfig


class MultiWalkerInterfaceFactory(BaseInterfaceFactory):
    """
    MultiWalker 环境的接口工厂类

    继承 BaseInterfaceFactory，需要实现三个抽象方法。
    重写 _dict_to_config 以处理 MultiWalker 特定的嵌套结构。
    """

    def _get_base_interface_cls(self) -> Type:
        """
        返回基础接口类

        :return: MultiWalkerEnvInterface 类
        """
        from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
            MultiWalkerEnvInterface,
        )

        return MultiWalkerEnvInterface

    def _get_mmarl_env_cls(self) -> Type:
        """
        返回带 hook 的 MMARL 环境类

        :return: MMARLMultiWalkerEnv 类
        """
        from mmarl.framework.envs.multiwalker.mmarl.mmarl_multiwalker_env import (
            MMARLMultiWalkerEnv,
        )

        return MMARLMultiWalkerEnv

    def _get_env_config_cls(self) -> Type:
        """
        返回环境配置类

        :return: MultiWalkerEnvConfig 类
        """
        from mmarl.framework.envs.multiwalker.mmarl.config import (
            MultiWalkerEnvConfig,
        )

        return MultiWalkerEnvConfig

    def _dict_to_config(self, env_dict: dict[str, Any]) -> "BaseEnvConfig":
        """
        从 dict 构造 MultiWalkerEnvConfig 对象

        处理从 HARL env_args（包含 custom 和 disturbs 字典）到嵌套 dataclass 的转换。

        :param env_dict: 环境参数字典（HARL 格式，可能包含 custom 嵌套结构）
        :return: MultiWalkerEnvConfig 对象
        """
        from dataclasses import fields

        from mmarl.framework.envs.multiwalker.mmarl.config import (
            MultiWalkerEnvConfig,
            DisturbConfig,
            DisturbItemConfig,
        )

        config_cls = MultiWalkerEnvConfig
        config_fields = {f.name for f in fields(config_cls)}

        # 从 env_dict 中提取 Config 字段（排除 MMARL 内部字段和 custom 嵌套字段）
        config_kwargs: dict[str, Any] = {}

        # 处理普通字段
        for key, value in env_dict.items():
            # 跳过 MMARL 内部字段
            if key.startswith("_mmarl_"):
                continue
            # 跳过 custom 字段（需要特殊处理）
            if key == "custom":
                continue
            # 只提取 Config 类中定义的字段
            if key in config_fields:
                config_kwargs[key] = value

        # 处理 custom 字段（展开到 Config 字段）
        if "custom" in env_dict and isinstance(env_dict["custom"], dict):
            custom = env_dict["custom"]
            # 提取 custom 中的字段到 Config
            for key in [
                "scenario",
                "use_angle_reward",
                "talk",
                "is_eval",
                "reward_factor",
            ]:
                if key in custom and key in config_fields:
                    config_kwargs[key] = custom[key]

            # 处理 disturbs（转换为嵌套 DisturbConfig）
            if "disturbs" in custom and isinstance(custom["disturbs"], dict):
                disturbs_dict = custom["disturbs"]
                disturb_items = {}
                for disturb_type in [
                    "friction",
                    "motor",
                    "package_mass",
                    "skill_move_speed",
                ]:
                    if disturb_type in disturbs_dict and isinstance(
                        disturbs_dict[disturb_type], dict
                    ):
                        disturb_dict = disturbs_dict[disturb_type]
                        disturb_items[disturb_type] = DisturbItemConfig(
                            disturb_enabled=disturb_dict.get("disturb_enabled", False),
                            obs_enabled=disturb_dict.get("obs_enabled", False),
                        )
                config_kwargs["disturbs"] = DisturbConfig(**disturb_items)

            # 处理 eval_disturb
            if "eval_disturb" in custom and "eval_disturb" in config_fields:
                config_kwargs["eval_disturb"] = custom["eval_disturb"]

        # 构造 Config 对象
        return config_cls(**config_kwargs)


class MapdnInterfaceFactory(BaseInterfaceFactory):
    """
    MAPDN 环境的接口工厂类

    继承 BaseInterfaceFactory，需要实现三个抽象方法。
    重写 _dict_to_config 以处理 MAPDN 特定的配置结构。
    """

    def _get_base_interface_cls(self) -> Type:
        """
        返回基础接口类

        :return: MapdnEnvInterface 类
        """
        from mmarl.framework.envs.mapdn.harl.mapdn_interface import (
            MapdnEnvInterface,
        )

        return MapdnEnvInterface

    def _get_mmarl_env_cls(self) -> Type:
        """
        返回带 hook 的 MMARL 环境类

        :return: MMARLMapdnEnv 类
        """
        from mmarl.framework.envs.mapdn.mmarl.mmarl_mapdn_env import (
            MMARLMapdnEnv,
        )

        return MMARLMapdnEnv

    def _get_env_config_cls(self) -> Type:
        """
        返回环境配置类

        :return: MapdnEnvConfig 类
        """
        from mmarl.framework.envs.mapdn.mmarl.config import MapdnEnvConfig

        return MapdnEnvConfig

    def _dict_to_config(self, env_dict: dict[str, Any]) -> "BaseEnvConfig":
        """
        从 dict 构造 MapdnEnvConfig 对象

        处理从 HARL env_args 到 MapdnEnvConfig 的转换。

        :param env_dict: 环境参数字典（HARL 格式）
        :return: MapdnEnvConfig 对象
        """
        from dataclasses import fields

        from mmarl.framework.envs.mapdn.mmarl.config import MapdnEnvConfig

        config_cls = MapdnEnvConfig
        config_fields = {f.name for f in fields(config_cls)}

        # 从 env_dict 中提取 Config 字段（排除 MMARL 内部字段）
        config_kwargs: dict[str, Any] = {}

        # 处理普通字段
        for key, value in env_dict.items():
            # 跳过 MMARL 内部字段
            if key.startswith("_mmarl_"):
                continue
            # 跳过 events 字段（MMARL 使用 playbook_specs）
            if key == "events":
                continue
            # 只提取 Config 类中定义的字段
            if key in config_fields:
                config_kwargs[key] = value

        # 构造 Config 对象
        return config_cls(**config_kwargs)


class SumoInterfaceFactory(BaseInterfaceFactory):
    """
    SUMO 环境的接口工厂类

    继承 BaseInterfaceFactory，需要实现三个抽象方法。
    重写 _dict_to_config 以处理 SUMO 特定的配置结构。
    """

    def _get_base_interface_cls(self) -> Type:
        """
        返回基础接口类

        :return: SumoEnvInterface 类
        """
        from mmarl.framework.envs.sumo.harl.sumo_interface import (
            SumoEnvInterface,
        )

        return SumoEnvInterface

    def _get_mmarl_env_cls(self) -> Type:
        """
        返回带 hook 的 MMARL 环境类

        :return: MMARLSumoEnv 类
        """
        from mmarl.framework.envs.sumo.mmarl.mmarl_sumo_env import (
            MMARLSumoEnv,
        )

        return MMARLSumoEnv

    def _get_env_config_cls(self) -> Type:
        """
        返回环境配置类

        :return: SumoEnvConfig 类
        """
        from mmarl.framework.envs.sumo.mmarl.config import SumoEnvConfig

        return SumoEnvConfig

    def _dict_to_config(self, env_dict: dict[str, Any]) -> "BaseEnvConfig":
        """
        从 dict 构造 SumoEnvConfig 对象

        处理从 HARL env_args 到 SumoEnvConfig 的转换。

        :param env_dict: 环境参数字典（HARL 格式）
        :return: SumoEnvConfig 对象
        """
        from dataclasses import fields

        from mmarl.framework.envs.sumo.mmarl.config import SumoEnvConfig

        config_cls = SumoEnvConfig
        config_fields = {f.name for f in fields(config_cls)}

        # 从 env_dict 中提取 Config 字段（排除 MMARL 内部字段）
        config_kwargs: dict[str, Any] = {}

        # 处理普通字段
        for key, value in env_dict.items():
            # 跳过 MMARL 内部字段
            if key.startswith("_mmarl_"):
                continue
            # 跳过 events 字段（MMARL 使用 playbook_specs）
            if key == "events":
                continue
            # 只提取 Config 类中定义的字段
            if key in config_fields:
                config_kwargs[key] = value

        # 构造 Config 对象
        return config_cls(**config_kwargs)


class OvercookedInterfaceFactory(BaseInterfaceFactory):
    """
    Overcooked 环境的接口工厂类

    继承 BaseInterfaceFactory，需要实现三个抽象方法。
    重写 _dict_to_config 以处理 Overcooked 特定的配置结构。
    """

    def _get_base_interface_cls(self) -> Type:
        """
        返回基础接口类

        :return: OvercookedEnvInterface 类
        """
        from mmarl.framework.envs.overcooked.harl.overcooked_interface import (
            OvercookedEnvInterface,
        )

        return OvercookedEnvInterface

    def _get_mmarl_env_cls(self) -> Type:
        """
        返回带 hook 的 MMARL 环境类

        :return: MMARLOvercookedEnv 类
        """
        from mmarl.framework.envs.overcooked.mmarl.mmarl_overcooked_env import (
            MMARLOvercookedEnv,
        )

        return MMARLOvercookedEnv

    def _get_env_config_cls(self) -> Type:
        """
        返回环境配置类

        :return: OvercookedEnvConfig 类
        """
        from mmarl.framework.envs.overcooked.mmarl.config import (
            OvercookedEnvConfig,
        )

        return OvercookedEnvConfig

    def _dict_to_config(self, env_dict: dict[str, Any]) -> "BaseEnvConfig":
        """
        从 dict 构造 OvercookedEnvConfig 对象

        处理从 HARL env_args 到 OvercookedEnvConfig 的转换。

        :param env_dict: 环境参数字典（HARL 格式）
        :return: OvercookedEnvConfig 对象
        """
        from dataclasses import fields

        from mmarl.framework.envs.overcooked.mmarl.config import (
            OvercookedEnvConfig,
        )

        config_cls = OvercookedEnvConfig
        config_fields = {f.name for f in fields(config_cls)}

        # 从 env_dict 中提取 Config 字段（排除 MMARL 内部字段）
        config_kwargs: dict[str, Any] = {}

        # 处理普通字段
        for key, value in env_dict.items():
            # 跳过 MMARL 内部字段
            if key.startswith("_mmarl_"):
                continue
            # 跳过 events 字段（MMARL 使用 playbook_specs）
            if key == "events":
                continue
            # 只提取 Config 类中定义的字段
            if key in config_fields:
                config_kwargs[key] = value

        # 处理 rew_shaping_params（如果存在）
        if "rew_shaping_params" in env_dict and isinstance(
            env_dict["rew_shaping_params"], dict
        ):
            rew_params = env_dict["rew_shaping_params"]
            # 提取奖励塑形参数到 Config 字段
            if "PLACEMENT_IN_POT_REW" in rew_params:
                config_kwargs["placement_in_pot_rew"] = rew_params[
                    "PLACEMENT_IN_POT_REW"
                ]
            if "DISH_PICKUP_REWARD" in rew_params:
                config_kwargs["dish_pickup_reward"] = rew_params[
                    "DISH_PICKUP_REWARD"
                ]
            if "SOUP_PICKUP_REWARD" in rew_params:
                config_kwargs["soup_pickup_reward"] = rew_params[
                    "SOUP_PICKUP_REWARD"
                ]

        # 构造 Config 对象
        return config_cls(**config_kwargs)


class EnvId(str, Enum):
    """
    环境标识符枚举

    每个枚举项包含：
    - value: HARL 旧世界的 env_name 字符串，用于兼容
    - raw_env_cls: HARL 原始环境类（可选）
    - interface_factory: MMARL interface 工厂函数（可选）

    使用示例：
        >>> env_id = EnvId.PETTINGZOO_MW
        >>> env_name = env_id.harl_name  # 获取 HARL 兼容字符串
        >>> env = env_id.interface_factory.make_train_env(seed, n_threads, env_args)  # 调用工厂方法
    """

    # 类型注解：用于类型检查器识别动态属性
    raw_env_cls: Optional[Type[Any]]
    interface_factory: Optional[BaseInterfaceFactory]
    # ==============================================
    # Multiwalker 相关环境
    # ==============================================
    PETTINGZOO_MW = (
        "pettingzoo_mw",
        None,  # raw_env_cls 将在运行时动态导入以避免循环依赖
        MultiWalkerInterfaceFactory(),  # interface_factory: 使用 MultiWalkerEnvInterface
    )

    # ==============================================
    # 其他环境（占位，待后续补充）
    # ==============================================
    SMAC = ("smac", None, None)
    SMACV2 = ("smacv2", None, None)
    MAMUJOCO = ("mamujoco", None, None)
    PETTINGZOO_MPE = ("pettingzoo_mpe", None, None)
    GYM = ("gym", None, None)
    FOOTBALL = ("football", None, None)
    LAG = ("lag", None, None)
    SUMO = (
        "sumo",
        None,  # raw_env_cls 将在运行时动态导入以避免循环依赖
        SumoInterfaceFactory(),  # interface_factory: 使用 SumoEnvInterface
    )
    SUMO_LLM = ("sumo_llm", None, None)
    MAPDN = (
        "mapdn",
        None,  # raw_env_cls 将在运行时动态导入以避免循环依赖
        MapdnInterfaceFactory(),  # interface_factory: 使用 MapdnEnvInterface
    )
    MAPDN_LLM = ("mapdn_llm", None, None)
    PETTINGZOO_MW_LLM = ("pettingzoo_mw_llm", None, None)
    DEXHANDS = ("dexhands", None, None)
    OVERCOOKED = (
        "overcooked",
        None,  # raw_env_cls 动态导入
        OvercookedInterfaceFactory(),  # interface_factory
    )

    def __new__(
        cls,
        harl_name: str,
        raw_env_cls: Optional[Type],
        interface_factory: Optional[BaseInterfaceFactory],
    ):
        """
        构造多字段枚举项

        :param harl_name: HARL 旧世界的 env_name 字符串
        :param raw_env_cls: HARL 原始环境类（可选）
        :param interface_factory: MMARL interface 工厂类实例（可选）
        """
        obj = str.__new__(cls, harl_name)
        obj._value_ = harl_name
        obj.raw_env_cls = raw_env_cls
        obj.interface_factory = interface_factory
        return obj

    @property
    def harl_name(self) -> str:
        """
        获取 HARL 兼容的环境名称字符串

        :return: 环境名称字符串
        """
        return self.value
