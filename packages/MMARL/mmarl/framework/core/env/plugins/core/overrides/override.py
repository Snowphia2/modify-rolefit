"""
Override 机制：允许实验目录下的 overrides/ 文件夹中定义自定义类来替换框架默认实现

设计原则：
- @override_candidate(OriginalClass): 装饰器标记一个类为 override 候选
- OverrideConfig: 配置基类，子类通过 register() 方法显式启用 override
- 双层验证：register() 时验证装饰器匹配，加载完成后警告未启用的候选
"""

import hashlib
import importlib.util
import logging
import sys
import types
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Type, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


class OverrideRegistry:
    """
    单例注册表，存储 override 映射

    包含两个映射：
    - _candidates: @override_candidate 标记的映射 {原类: 替换类}
    - _active: 实际生效的映射 {原类: 替换类}
    """

    _instance: "OverrideRegistry | None" = None
    _candidates: dict[Type, Type]
    _active: dict[Type, Type]

    def __new__(cls) -> "OverrideRegistry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._candidates = {}
            cls._instance._active = {}
        return cls._instance

    def register_candidate(self, original_cls: Type, override_cls: Type) -> None:
        """
        注册一个 override 候选

        :param original_cls: 原类
        :param override_cls: 替换类
        """
        if original_cls in self._candidates:
            logger.warning(
                f"Override 候选 {override_cls.__name__} 已存在，"
                f"覆盖之前的 {self._candidates[original_cls].__name__}"
            )
        self._candidates[original_cls] = override_cls
        logger.debug(
            f"注册 override 候选: {original_cls.__name__} -> {override_cls.__name__}"
        )

    def register_active(self, original_cls: Type, override_cls: Type) -> None:
        """
        注册一个激活的 override

        :param original_cls: 原类
        :param override_cls: 替换类
        """
        # 验证：override 类必须被标记为候选
        if override_cls not in self._candidates.values():
            raise ValueError(
                f"Override 类 {override_cls.__name__} 未被标记为候选。"
                f"请使用 @override_candidate({original_cls.__name__}) 装饰器标记。"
            )

        # 验证：装饰器中的 original_cls 必须匹配
        candidate_original = None
        for orig, override in self._candidates.items():
            if override == override_cls:
                candidate_original = orig
                break

        if candidate_original is None:
            raise ValueError(
                f"无法找到 {override_cls.__name__} 对应的原类。"
                f"这不应该发生，请检查代码。"
            )

        if candidate_original != original_cls:
            raise ValueError(
                f"Override 注册不匹配："
                f"装饰器标记为 {candidate_original.__name__} 的候选，"
                f"但 register() 中指定为 {original_cls.__name__}"
            )

        self._active[original_cls] = override_cls
        logger.info(
            f"启用 override: {original_cls.__name__} -> {override_cls.__name__}"
        )

    def resolve(self, cls: Type[T]) -> Type[T]:
        """
        解析类：如果有 override 则返回替换类，否则返回原类

        :param cls: 原类
        :return: 替换类或原类
        """
        return self._active.get(cls, cls)

    def get_unused_candidates(self) -> list[tuple[Type, Type]]:
        """
        获取未被启用的候选列表

        :return: [(原类, 替换类), ...]
        """
        unused = []
        for original_cls, override_cls in self._candidates.items():
            if original_cls not in self._active:
                unused.append((original_cls, override_cls))
        return unused

    def get_active_overrides(self) -> list[tuple[Type, Type]]:
        """
        获取已启用的 override 列表

        :return: [(原类, 替换类), ...]
        """
        return list(self._active.items())


# 全局单例
_registry = OverrideRegistry()


def override_candidate(original_cls: Type) -> Callable[[Type[T]], Type[T]]:
    """
    装饰器：标记一个类为 override 候选

    使用示例：
        @override_candidate(SpeedChangeEvent)
        class MySpeedChangeEvent(BaseEvent):
            ...

    :param original_cls: 要被替换的原类
    :return: 装饰器函数
    """

    def decorator(override_cls: Type[T]) -> Type[T]:
        _registry.register_candidate(original_cls, override_cls)
        # 在类上添加标记，用于后续验证
        override_cls._override_candidate_for = original_cls  # type: ignore[attr-defined]
        return override_cls

    return decorator


class OverrideConfig(ABC):
    """
    配置基类，子类通过 register() 方法显式启用 override

    使用示例：
        class ExperimentOverrideConfig(OverrideConfig):
            def configure(self) -> None:
                self.register(SpeedChangeEvent, MySpeedChangeEvent)
    """

    def __init__(self) -> None:
        """初始化配置"""
        self._registry = _registry

    def register(self, original: Type, override: Type) -> None:
        """
        注册一个激活的 override

        :param original: 原类
        :param override: 替换类
        """
        self._registry.register_active(original, override)

    @abstractmethod
    def configure(self) -> None:
        """
        配置方法：子类必须实现此方法，在其中调用 register() 启用 override
        """
        pass


def _find_existing_module(py_file: Path) -> types.ModuleType | None:
    """
    查找 sys.modules 中是否已存在指向同一文件的模块

    用于避免模块重复导入问题：当 exp_config.py 通过正常路径导入 overrides 目录下
    的模块时，load_overrides() 不应再次动态加载同一文件，否则会导致同名类有不同的
    模块路径，isinstance() 会返回 False。

    :param py_file: Python 文件路径
    :return: 已存在的模块对象，若不存在则返回 None
    """
    py_file_resolved = py_file.resolve()
    for mod in sys.modules.values():
        mod_file = getattr(mod, "__file__", None)
        if mod_file is not None:
            try:
                if Path(mod_file).resolve() == py_file_resolved:
                    return mod
            except (OSError, ValueError):
                # 忽略无法解析的路径
                continue
    return None


def load_overrides(overrides_dir: Path) -> None:
    """
    扫描 overrides 目录，导入模块，执行配置

    :param overrides_dir: overrides 目录路径
    """
    if not overrides_dir.exists():
        logger.debug(f"Override 目录不存在: {overrides_dir}")
        return

    if not overrides_dir.is_dir():
        logger.warning(f"Override 路径不是目录: {overrides_dir}")
        return

    logger.info("=" * 60)
    logger.info("MMARL Override System")
    logger.info("=" * 60)

    # ─────────────────────────────────────────────────────────────
    # 创建虚拟包，使 overrides 目录内的模块支持相对导入
    # ─────────────────────────────────────────────────────────────
    dir_hash = hashlib.md5(str(overrides_dir).encode()).hexdigest()[:8]
    package_name = f"_mmarl_overrides_{dir_hash}"

    if package_name not in sys.modules:
        pkg = types.ModuleType(package_name)
        pkg.__path__ = [str(overrides_dir)]
        pkg.__package__ = package_name
        pkg.__file__ = str(overrides_dir / "__init__.py")
        sys.modules[package_name] = pkg

    # 1. 扫描并导入所有 Python 模块（除了 __init__.py）
    python_files = list(overrides_dir.glob("*.py"))
    python_files = [f for f in python_files if f.name != "__init__.py"]

    for py_file in python_files:
        module_name = f"{package_name}.{py_file.stem}"

        # ─────────────────────────────────────────────────────────────
        # 检查是否已通过正常路径导入过此文件
        # 如果已导入，复用该模块，避免类型身份不匹配问题
        # ─────────────────────────────────────────────────────────────
        existing_mod = _find_existing_module(py_file)
        if existing_mod is not None:
            sys.modules[module_name] = existing_mod
            logger.debug(f"复用已导入模块: {py_file.name} ({existing_mod.__name__})")
            continue

        spec = importlib.util.spec_from_file_location(
            module_name,
            py_file,
            submodule_search_locations=[str(overrides_dir)],
        )
        if spec is None or spec.loader is None:
            logger.warning(f"无法加载模块: {py_file}")
            continue

        module = importlib.util.module_from_spec(spec)
        module.__package__ = package_name  # 关键：设置包名，使相对导入工作
        sys.modules[module_name] = module  # 注册到 sys.modules
        spec.loader.exec_module(module)
        logger.debug(f"已加载模块: {py_file.name}")

    # 2. 导入 __init__.py 并执行配置
    init_file = overrides_dir / "__init__.py"
    if init_file.exists():
        init_module_name = f"{package_name}.__init__"
        init_spec = importlib.util.spec_from_file_location(
            init_module_name,
            init_file,
            submodule_search_locations=[str(overrides_dir)],
        )
        if init_spec is not None and init_spec.loader is not None:
            init_module = importlib.util.module_from_spec(init_spec)
            init_module.__package__ = package_name
            sys.modules[init_module_name] = init_module
            init_spec.loader.exec_module(init_module)

            # 查找 OverrideConfig 子类并实例化
            for name in dir(init_module):
                obj = getattr(init_module, name)
                if (
                    isinstance(obj, type)
                    and issubclass(obj, OverrideConfig)
                    and obj != OverrideConfig
                ):
                    config_instance = obj()
                    config_instance.configure()
                    logger.info(f"已执行配置: {name}")

    # 3. 打印摘要
    active_overrides = _registry.get_active_overrides()
    if active_overrides:
        logger.info("[Override] 已启用:")
        for original_cls, override_cls in active_overrides:
            logger.info(f"  - {original_cls.__name__} -> {override_cls.__name__}")

    unused_candidates = _registry.get_unused_candidates()
    if unused_candidates:
        logger.warning("[Warning] 以下候选类未被启用:")
        for original_cls, override_cls in unused_candidates:
            logger.warning(
                f"  - {override_cls.__name__} (标记为 {original_cls.__name__} 的候选)"
            )

    logger.info("=" * 60)


def resolve_class(cls: Type[T]) -> Type[T]:
    """
    解析类：如果有 override 则返回替换类，否则返回原类

    这是对外提供的便捷函数，内部调用 registry.resolve()

    :param cls: 原类
    :return: 替换类或原类
    """
    return _registry.resolve(cls)
