"""
MMARL 接口工厂基类

设计原则：
- 所有 MMARL 环境的 VecEnv 封装逻辑都在这里
- envs_tools.py 只需要调用 make_train_env/make_eval_env/make_render_env，不涉及任何实现细节
- 子类只需实现两个抽象方法：返回基础接口类和 MMARL 环境类
"""

from abc import ABC, abstractmethod
from typing import Type, TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from mmarl.framework.core.env.interface_base import MMARLEnvInterfaceBase
    from mmarl.framework.core.configs.configs import BaseEnvConfig
    from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
    from mmarl.framework.core.env.plugins.core.metrics import MetricSpec

from mmarl.framework.core.env.plugins.core.overrides.override import resolve_class
from common_logger import get_logger

logger = get_logger(__name__)


class BaseInterfaceFactory(ABC):
    """
    MMARL 接口工厂基类 - 包含完整的 VecEnv 封装逻辑

    职责：
    - 提供 make_train_env/make_eval_env/make_render_env 方法供 envs_tools.py 调用
    - 处理 VecEnv 封装、seed 设置等公共逻辑
    - 子类只需实现两个抽象方法即可
    """

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 子类必须实现：返回具体的环境类
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    @abstractmethod
    def _get_base_interface_cls(self) -> Type:
        """
        返回基础接口类

        例如：MultiWalkerEnvInterface
        """
        pass

    @abstractmethod
    def _get_mmarl_env_cls(self) -> Type:
        """
        返回带 hook 的 MMARL 环境类

        例如：MMARLMultiWalkerEnv
        """
        pass

    @abstractmethod
    def _get_env_config_cls(self) -> Type["BaseEnvConfig"]:
        """
        返回环境配置类

        用于从 dict 构造 Config 对象。

        例如：MultiWalkerEnvConfig
        """
        pass

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 子类可覆写：创建单个环境实例的方法
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _create_train_instance(
        self,
        env_cfg: "BaseEnvConfig",
        playbook_specs: list["PlaybookSpec"] | None = None,
        metric_cfgs: list["MetricSpec"] | None = None,
        env_rank: int = 0,
        n_threads: int = 1,
    ) -> "MMARLEnvInterfaceBase":
        """
        创建训练环境实例

        :param env_cfg: 环境配置对象
        :param playbook_specs: playbook 配置列表
        :param metric_cfgs: metric 配置列表（可选）
        :param env_rank: 环境在 VecEnv 中的 rank
        :param n_threads: 并行环境数量（用于全局步数估算）
        :return: 环境实例
        """
        env = self._create_env_instance(env_cfg, playbook_specs, metric_cfgs)
        env.env_rank = env_rank

        # ════════════════════════════════════════════════════════════════
        # 如果是 MMARLEnvInterfaceWithPluginsBase，设置 n_rollout_threads（用于全局步数估算）
        # ════════════════════════════════════════════════════════════════
        from mmarl.framework.core.env.interface_with_plugins_base import MMARLEnvInterfaceWithPluginsBase

        if isinstance(env, MMARLEnvInterfaceWithPluginsBase):
            env.set_n_rollout_threads(n_threads)

        return env

    def _create_eval_instance(
        self,
        env_cfg: "BaseEnvConfig",
        playbook_specs: list["PlaybookSpec"] | None = None,
        metric_cfgs: list["MetricSpec"] | None = None,
        env_rank: int = 0,
        n_threads: int = 1,
    ) -> "MMARLEnvInterfaceBase":
        """
        创建评估环境实例（设置 is_eval）

        :param env_cfg: 环境配置对象
        :param playbook_specs: playbook 配置列表
        :param metric_cfgs: metric 配置列表（可选）
        :param env_rank: 环境在 VecEnv 中的 rank
        :param n_threads: 并行环境数量（用于全局步数估算）
        :return: 环境实例
        """
        if hasattr(env_cfg, "is_eval"):
            env_cfg.is_eval = True  # type: ignore

        env = self._create_env_instance(env_cfg, playbook_specs, metric_cfgs)
        env.is_eval = True
        env.env_rank = env_rank

        # ════════════════════════════════════════════════════════════════
        # 如果是 MMARLEnvInterfaceWithPluginsBase，设置 n_rollout_threads（用于全局步数估算）
        # ════════════════════════════════════════════════════════════════
        from mmarl.framework.core.env.interface_with_plugins_base import MMARLEnvInterfaceWithPluginsBase

        if isinstance(env, MMARLEnvInterfaceWithPluginsBase):
            env.set_n_rollout_threads(n_threads)

        return env

    def _create_render_instance(
        self,
        env_cfg: "BaseEnvConfig",
        playbook_specs: list["PlaybookSpec"] | None = None,
        metric_cfgs: list["MetricSpec"] | None = None,
    ) -> "MMARLEnvInterfaceBase":
        """
        创建渲染环境实例（设置 render_mode）

        :param env_cfg: 环境配置对象
        :param playbook_specs: playbook 配置列表
        :param metric_cfgs: metric 配置列表（可选）
        :return: 环境实例
        """
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 设置 render_mode（无论 env_cfg 是否有该属性）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        if hasattr(env_cfg, "render_mode"):
            env_cfg.render_mode = "rgb_array"  # type: ignore
        else:
            # 如果 env_cfg 没有 render_mode 属性，动态添加
            setattr(env_cfg, "render_mode", "rgb_array")

        return self._create_env_instance(env_cfg, playbook_specs, metric_cfgs)

    def _create_render_instance_with_rank(
        self,
        env_cfg: "BaseEnvConfig",
        playbook_specs: list["PlaybookSpec"] | None = None,
        metric_cfgs: list["MetricSpec"] | None = None,
        env_rank: int = 0,
        n_threads: int = 1,
    ) -> "MMARLEnvInterfaceBase":
        """
        创建渲染环境实例（设置 render_mode、env_rank、n_rollout_threads）

        用于并行渲染场景，每个环境需要有自己的 rank 以便 Playbook 区分。

        :param env_cfg: 环境配置对象
        :param playbook_specs: playbook 配置列表
        :param metric_cfgs: metric 配置列表（可选）
        :param env_rank: 环境在 VecEnv 中的 rank
        :param n_threads: 并行环境数量
        :return: 环境实例
        """
        env = self._create_render_instance(env_cfg, playbook_specs, metric_cfgs)
        env.env_rank = env_rank

        # 如果是 MMARLEnvInterfaceWithPluginsBase，设置 n_rollout_threads
        from mmarl.framework.core.env.interface_with_plugins_base import MMARLEnvInterfaceWithPluginsBase

        if isinstance(env, MMARLEnvInterfaceWithPluginsBase):
            env.set_n_rollout_threads(n_threads)

        return env

    def make_single_env_with_rank(
        self,
        seed: int,
        env_cfg: "BaseEnvConfig",
        playbook_specs: list["PlaybookSpec"] | None = None,
        metric_cfgs: list["MetricSpec"] | None = None,
        rank: int = 0,
        is_eval: bool = True,
        render_mode: bool = False,
    ) -> "MMARLEnvInterfaceBase":
        """
        创建指定 rank 的单个环境（用于调试）

        与 VecEnv 不同，此方法直接返回单个环境实例，不进行 VecEnv 封装。

        :param seed: 随机种子
        :param env_cfg: 环境配置对象
        :param playbook_specs: playbook 配置列表（可选）
        :param metric_cfgs: metric 配置列表（可选）
        :param rank: 环境 rank（用于 Playbook 参数扫描）
        :param is_eval: 是否为评估模式
        :param render_mode: 是否启用渲染模式
        :return: 单个环境实例
        """
        # 1. 根据模式选择创建方法
        if render_mode:
            # 渲染模式：设置 render_mode
            if hasattr(env_cfg, "render_mode"):
                env_cfg.render_mode = "rgb_array"  # type: ignore
            else:
                setattr(env_cfg, "render_mode", "rgb_array")
            env = self._create_env_instance(env_cfg, playbook_specs, metric_cfgs)
        elif is_eval:
            # 评估模式：设置 is_eval
            if hasattr(env_cfg, "is_eval"):
                env_cfg.is_eval = True  # type: ignore
            env = self._create_env_instance(env_cfg, playbook_specs, metric_cfgs)
            env.is_eval = True
        else:
            # 训练模式
            env = self._create_env_instance(env_cfg, playbook_specs, metric_cfgs)

        # 2. 设置 rank 和 n_rollout_threads
        env.env_rank = rank

        from mmarl.framework.core.env.interface_with_plugins_base import MMARLEnvInterfaceWithPluginsBase

        if isinstance(env, MMARLEnvInterfaceWithPluginsBase):
            env.set_n_rollout_threads(1)  # 单环境，n_threads=1

        # 3. 设置种子
        env.seed(seed + rank * 1000)

        return env

    def _make_render_vecenv(
        self, seed: int, n_threads: int, env_args: dict[str, Any]
    ) -> tuple[Any, bool, bool, bool, int]:
        """
        创建渲染 VecEnv（并行模式）

        :param seed: 随机种子
        :param n_threads: 并行环境数量
        :param env_args: 环境参数字典（包含 _mmarl_env_cfg 等）
        :return: (env, manual_render, manual_expand_dims, manual_delay, env_num)
        """
        env_cfg, playbook_specs, metric_cfgs = self._extract_mmarl_eval_args(env_args)

        def get_env_fn(rank: int):
            def init_env():
                env = self._create_render_instance_with_rank(
                    env_cfg,
                    playbook_specs,
                    metric_cfgs,
                    env_rank=rank,
                    n_threads=n_threads,
                )
                env.seed(seed * 60000 + rank * 1000)
                return env

            return init_env

        vecenv = self._wrap_vec_env(get_env_fn, n_threads)
        # 并行模式：manual_expand_dims=False（VecEnv 已经处理了 batch 维度）
        return vecenv, True, False, False, n_threads

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 公共方法：返回 VecEnv，供 envs_tools.py 调用
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def make_train_env(
        self, seed: int, n_threads: int, env_args: dict[str, Any]
    ) -> Any:
        """
        创建训练 VecEnv

        :param seed: 随机种子
        :param n_threads: 并行环境数量
        :param env_args: 环境参数字典（包含 _mmarl_env_cfg 等）
        :return: VecEnv 实例
        """
        env_cfg, playbook_specs, metric_cfgs = self._extract_mmarl_args(env_args)

        def get_env_fn(rank: int):
            def init_env():
                env = self._create_train_instance(
                    env_cfg,
                    playbook_specs,
                    metric_cfgs,
                    env_rank=rank,
                    n_threads=n_threads,
                )
                env.seed(seed + rank * 1000)
                return env

            return init_env

        return self._wrap_vec_env(get_env_fn, n_threads)

    def make_eval_env(self, seed: int, n_threads: int, env_args: dict[str, Any]) -> Any:
        """
        创建评估 VecEnv

        :param seed: 随机种子
        :param n_threads: 并行环境数量
        :param env_args: 环境参数字典（包含 _mmarl_env_cfg 等）
        :return: VecEnv 实例
        """
        env_cfg, playbook_specs, metric_cfgs = self._extract_mmarl_eval_args(env_args)

        def get_env_fn(rank: int):
            def init_env():
                env = self._create_eval_instance(
                    env_cfg,
                    playbook_specs,
                    metric_cfgs,
                    env_rank=rank,
                    n_threads=n_threads,
                )
                env.seed(seed * 50000 + rank * 10000)
                return env

            return init_env

        return self._wrap_vec_env(get_env_fn, n_threads)

    def make_render_env(
        self, seed: int, env_args: dict[str, Any], n_threads: int = 1
    ) -> tuple[Any, bool, bool, bool, int]:
        """
        创建渲染环境

        :param seed: 随机种子
        :param env_args: 环境参数字典（包含 _mmarl_env_cfg 等）
        :param n_threads: 并行环境数量（默认 1，串行模式）
        :return: (env, manual_render, manual_expand_dims, manual_delay, env_num)
        """
        if n_threads == 1:
            # 串行模式：保持原有逻辑
            env_cfg, playbook_specs, metric_cfgs = self._extract_mmarl_eval_args(
                env_args
            )
            env = self._create_render_instance(env_cfg, playbook_specs, metric_cfgs)
            env.seed(seed * 60000)
            # manual_render, manual_expand_dims, manual_delay, env_num
            return env, True, True, False, 1
        else:
            # 并行模式：创建 VecEnv
            return self._make_render_vecenv(seed, n_threads, env_args)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 内部方法
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _extract_mmarl_args(
        self, env_args: dict[str, Any]
    ) -> tuple["BaseEnvConfig", list["PlaybookSpec"] | None, list["MetricSpec"] | None]:
        """
        从 env_args 中提取 MMARL 配置 (默认/Train)

        如果 _mmarl_env_cfg 存在且是 Config 对象，直接使用；
        如果 _mmarl_env_cfg 存在但是 dict，转换为 Config；
        如果 _mmarl_env_cfg 不存在，从 env_args 的普通字段构造 Config。

        :param env_args: 环境参数字典
        :return: (env_cfg, playbook_specs, metric_cfgs)
        """
        from mmarl.framework.core.configs.configs import BaseEnvConfig

        env_cfg_raw = env_args.get("_mmarl_env_cfg")

        # 如果 _mmarl_env_cfg 存在且是 Config 对象，直接使用
        if isinstance(env_cfg_raw, BaseEnvConfig):
            env_cfg = env_cfg_raw
        # 如果 _mmarl_env_cfg 存在但是 dict，转换为 Config
        elif isinstance(env_cfg_raw, dict):
            env_cfg = self._dict_to_config(env_cfg_raw)
        # 如果 _mmarl_env_cfg 不存在，从 env_args 的普通字段构造 Config
        elif env_cfg_raw is None:
            env_cfg = self._dict_to_config(env_args)
        else:
            raise TypeError(
                f"_mmarl_env_cfg 必须是 BaseEnvConfig 实例或 dict，但得到 {type(env_cfg_raw)}。"
                "在 MMARL 内部，配置必须使用强类型 Config 对象。"
            )

        playbook_specs = env_args.get("_mmarl_playbook_specs", None)
        metric_cfgs = env_args.get("_mmarl_metric_cfgs", None)
        return env_cfg, playbook_specs, metric_cfgs

    def _extract_mmarl_eval_args(
        self, env_args: dict[str, Any]
    ) -> tuple["BaseEnvConfig", list["PlaybookSpec"] | None, list["MetricSpec"] | None]:
        """
        从 env_args 中提取 Eval 专用的 MMARL 配置

        如果存在 eval 专用配置，则返回之；否则回退到 train 配置。

        :param env_args: 环境参数字典
        :return: (env_cfg, playbook_specs, metric_cfgs)
        """
        from mmarl.framework.core.configs.configs import BaseEnvConfig

        logger.debug("_extract_mmarl_eval_args 被调用")
        logger.debug(
            "'_mmarl_eval_env_cfg' in env_args: %s", "_mmarl_eval_env_cfg" in env_args
        )
        logger.debug(
            "'_mmarl_eval_playbook_specs' in env_args: %s",
            "_mmarl_eval_playbook_specs" in env_args,
        )

        if "_mmarl_eval_env_cfg" in env_args:
            logger.debug("✓ 找到 _mmarl_eval_env_cfg")
            env_cfg_raw = env_args["_mmarl_eval_env_cfg"]

            # 如果 _mmarl_eval_env_cfg 存在且是 Config 对象，直接使用
            if isinstance(env_cfg_raw, BaseEnvConfig):
                env_cfg = env_cfg_raw
            # 如果 _mmarl_eval_env_cfg 存在但是 dict，转换为 Config
            elif isinstance(env_cfg_raw, dict):
                env_cfg = self._dict_to_config(env_cfg_raw)
            elif env_cfg_raw is None:
                env_cfg = cast(BaseEnvConfig, env_args.get("_mmarl_env_cfg"))
                logger.warning(
                    "_mmarl_eval_env_cfg is not found, use _mmarl_env_cfg instead"
                )
            else:
                raise TypeError(
                    f"_mmarl_eval_env_cfg 必须是 BaseEnvConfig 实例或 dict，但得到 {type(env_cfg_raw)}。"
                    "在 MMARL 内部，配置必须使用强类型 Config 对象。"
                )

            playbook_specs = env_args.get("_mmarl_eval_playbook_specs", None)
            logger.debug("playbook_specs=%s", playbook_specs)
            # metric 目前共享
            metric_cfgs = env_args.get("_mmarl_metric_cfgs", None)
            logger.debug("✓ 返回 eval 配置")
            return env_cfg, playbook_specs, metric_cfgs

        logger.debug("✗ 未找到 _mmarl_eval_env_cfg，回退到 train 配置")
        return self._extract_mmarl_args(env_args)

    def _dict_to_config(self, env_dict: dict[str, Any]) -> "BaseEnvConfig":
        """
        从 dict 构造 Config 对象

        这是 MMARL 内部从 dict 到 Config 的转换点。
        子类可以覆写此方法以实现自定义的转换逻辑。

        注意：此方法仅在以下情况被调用：
        1. `_mmarl_env_cfg` 不存在，需要从 HARL 格式的 `env_args` 构造 Config
        2. `_mmarl_env_cfg` 存在但是 dict（理论上不应该发生，但为了健壮性保留）

        正常流程中，`_mmarl_env_cfg` 应该是 Config 对象，不会调用此方法。

        :param env_dict: 环境参数字典（HARL 格式，可能包含 custom 嵌套结构）
        :return: Config 对象
        """
        from dataclasses import fields

        config_cls = self._get_env_config_cls()

        # 提取 Config 类的字段名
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

        # 处理 custom 字段（通用处理）
        # 这是为了兼容 HARL 格式的 env_args，其中 custom 是嵌套结构
        # 子类可以覆写此方法以实现特定环境的 custom 字段处理逻辑
        if "custom" in env_dict and isinstance(env_dict["custom"], dict):
            custom = env_dict["custom"]
            # 提取 custom 中的字段到 Config（仅当字段在 Config 类中定义时）
            for key, value in custom.items():
                if key in config_fields:
                    config_kwargs[key] = value

        # 构造 Config 对象
        return config_cls(**config_kwargs)

    def _wrap_vec_env(self, get_env_fn, n_threads: int) -> Any:
        """
        封装为 VecEnv

        :param get_env_fn: 环境工厂函数
        :param n_threads: 并行环境数量
        :return: VecEnv 实例
        """
        from harl.envs.env_wrappers import ShareSubprocVecEnv, ShareDummyVecEnv

        if n_threads == 1:
            return ShareDummyVecEnv([get_env_fn(0)])
        return ShareSubprocVecEnv([get_env_fn(i) for i in range(n_threads)])

    def _create_env_instance(
        self,
        env_cfg: "BaseEnvConfig",
        playbook_specs: list["PlaybookSpec"] | None = None,
        metric_cfgs: list["MetricSpec"] | None = None,
    ) -> "MMARLEnvInterfaceBase":
        """
        公共创建逻辑：override 检查、动态类创建等

        :param env_cfg: 环境配置对象
        :param playbook_specs: playbook 配置列表（可选）
        :param metric_cfgs: metric 配置列表（可选）
        :return: 环境实例
        """
        logger.debug("_create_env_instance 被调用")
        logger.debug("playbook_specs=%s", playbook_specs)
        logger.debug("metric_cfgs=%s", metric_cfgs)

        # 获取基础接口类
        base_interface_cls = self._get_base_interface_cls()

        # 检查是否有 override
        resolved_interface_cls = env_cfg.get_interface_class() or resolve_class(base_interface_cls)
        if not issubclass(resolved_interface_cls, base_interface_cls):
            raise TypeError('Configured interface must extend the factory base interface')

        # 如果有 playbook 或 metric，使用带 hook 的版本
        if playbook_specs or metric_cfgs:
            mmarl_env_cls = self._get_mmarl_env_cls()

            # 如果基础接口类被 override 了，需要动态创建新的 MMARL 环境类
            if resolved_interface_cls != base_interface_cls:
                # 动态创建新的类，继承自 MMARLEnvInterfaceWithPluginsBase 和 override 版本
                # ⚠️ 注意继承顺序：MMARLEnvInterfaceWithPluginsBase 必须在前，这样 MRO 才能正确触发 hooks
                from mmarl.framework.core.env.interface_with_plugins_base import MMARLEnvInterfaceWithPluginsBase

                class OverriddenMMARLEnvInterfaceBase(MMARLEnvInterfaceWithPluginsBase, resolved_interface_cls):
                    """动态创建的 MMARL 环境，使用 override 的接口类"""

                    def __init__(
                        self,
                        cfg: "BaseEnvConfig",  # 改为接收 Config
                        playbook_specs: list["PlaybookSpec"] | None = None,
                        metric_cfgs: list["MetricSpec"] | None = None,
                    ):
                        # 1. 先初始化 MMARLEnvInterfaceWithPluginsBase（hook 功能）
                        # 只初始化 hook 相关属性，不调用 MMARLEnvInterfaceBase.__init__()
                        MMARLEnvInterfaceWithPluginsBase.__init__(self, playbook_specs, metric_cfgs)

                        # 2. 再初始化 override 的接口类（环境逻辑）
                        # 这会设置 library_env 和 root_env，并调用 MMARLEnvInterfaceBase.__init__()
                        resolved_interface_cls.__init__(self, cfg)

                return OverriddenMMARLEnvInterfaceBase(  # type: ignore
                    env_cfg,
                    playbook_specs=playbook_specs,
                    metric_cfgs=metric_cfgs,
                )
            else:
                # 没有 override，使用原始类
                return mmarl_env_cls(
                    env_cfg,
                    playbook_specs=playbook_specs,
                    metric_cfgs=metric_cfgs,
                )
        else:
            # 没有 hook 需求，使用基础接口（可能是 override 版本）
            return resolved_interface_cls(env_cfg)

    def create_env(self, env_cfg: "BaseEnvConfig") -> "MMARLEnvInterfaceBase":
        """创建单个环境，训练和独立评估共用接口选择与插件装配逻辑。"""
        return self._create_env_instance(env_cfg, env_cfg.playbook_specs, env_cfg.metric_cfgs)
