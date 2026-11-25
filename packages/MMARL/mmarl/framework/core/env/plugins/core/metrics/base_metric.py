"""
Metric 抽象：定义指标统计的协议和规范

设计原则：
- BaseMetric: 定义 metric hook 的接口（on_step, on_episode_end）
- MetricSpec: 描述一个 metric 的配置（name, impl_cls, params）
- Metric 通过 logger hook 机制注入，不直接依赖 env 类型
- 标准流程：on_step 返回数据值 → 自动存储 → compute_statistics 计算统计
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Type, Optional, TYPE_CHECKING

from mmarl.framework.core.env.plugins.core.metrics.statistics import statistics_dicts
from mmarl.framework.core.env.plugins.core.overrides.override import resolve_class


# ==============================================
# 【Wandb Summary 类型枚举】
# ==============================================


class WandbSummaryType(str, Enum):
    """
    Wandb 指标 summary 类型枚举

    支持 OmegaConf 序列化（继承 str）。
    """

    MAX = "max"
    MIN = "min"
    LAST = "last"
    MEAN = "mean"


if TYPE_CHECKING:
    from mmarl.framework.core.env import MMARLEnvInterfaceBase
    from mmarl.framework.core.env.interface_base import (
        GeneralObsType,
        GeneralShareObservationType,
        ActionAvailableType,
    )
else:
    # 运行时使用 Any 作为占位符
    from typing import Any as GeneralObsType
    from typing import Any as GeneralShareObservationType
    from typing import Any as ActionAvailableType


# ==============================================
# 【参数配置基类】
# ==============================================


@dataclass
class BaseParams:
    """
    参数配置基类

    所有 Metric/Event/Playbook 的参数配置都应继承此类。
    提供统一的参数配置接口。
    """

    pass


@dataclass
class BaseMetricParams(BaseParams):
    """
    Metric 参数配置基类

    所有 Metric 的参数配置都应继承此类。
    子类可以定义具体的参数字段。
    """

    pass


@dataclass
class RankGroup:
    """
    Rank 分组定义

    用于描述一组 rank 的集合，用于分组统计。
    """

    name: str  # 分组名称，如 "small", "large"
    ranks: list[int]  # 包含的 rank 列表


@dataclass
class RankGroupedMetricParams(BaseMetricParams):
    """
    分组 Metric 参数配置

    用于配置按 rank 分组的 Metric。
    """

    groups: list[RankGroup] = field(default_factory=list)  # Rank 分组列表
    include_overall: bool = True  # 是否同时输出总体统计


@dataclass
class StatisticsConfig:
    """
    统计配置

    用于配置 metric 的统计计算选项。
    """

    # 统计选项列表
    choices: list[str] = field(
        default_factory=lambda: [
            "cnt",
            "avg",
            "sum",
            "freq_distribute",
            "freq_larger_than",
        ]
    )
    # 频率分布参数
    freq_distribute_args: dict[str, Any] = field(default_factory=dict)
    # 大于阈值频率参数
    freq_larger_than_args: dict[str, Any] = field(default_factory=dict)
    # 大于阈值百分比参数
    freq_larger_than_percentage_args: dict[str, Any] = field(default_factory=dict)
    # 统计结果的键名前缀（默认使用 metric 的 name）
    key_name: Optional[str] = None


@dataclass
class StepTransition:
    """
    Step 转换数据结构

    包含一个 step 的所有信息，用于 Metric 的数据采集。
    替代原来的 dict[str, Any]，提供类型安全和更好的 IDE 支持。
    """

    observations: list[GeneralObsType]  # type: ignore[name-defined]
    share_observations: list[GeneralShareObservationType]  # type: ignore[name-defined]
    rewards: list[list[float]]
    dones: list[bool]
    infos: list[dict[str, Any]]
    action_available: list[ActionAvailableType] | None  # type: ignore[name-defined]
    env: "MMARLEnvInterfaceBase"  # 环境实例，用于直接访问 root_env 等


# ==============================================
# 【Metric 抽象】
# ==============================================


class BaseMetric(ABC):
    """
    Metric 基类：定义指标统计的协议

    Metric 通过 logger hook 机制注入，在 step/episode 结束时被调用。
    env 通过在 infos 中写入结构化字段为 metric 提供原材料。

    标准使用流程：
    1. after_step() 返回一个 float 值（或 None 跳过）
    2. 返回值自动存储到 _data 列表中
    3. compute_statistics() 使用 statistics_dicts 计算统计结果
    4. result() 返回统计结果字典

    设计哲学：
    - 消除特殊情况：after_step 返回 None 时自动跳过存储，无需额外判断
    - 数据驱动：原始数据自动累积，统计计算统一接口
    - 简洁实用：子类只需实现 after_step 提取数据，统计由父类完成
    """

    # 子类可覆写，声明该 metric 在 wandb 中的 summary 类型
    # 优先级：MetricSpec.wandb_summary > impl_cls.wandb_summary > WandbSummaryType.LAST（默认值）
    wandb_summary: WandbSummaryType | None = WandbSummaryType.LAST

    # 子类可覆写，声明该 metric 是否在 reset 时保留数据
    # 默认值为 True：reset 时保留数据，避免在 eval 场景下丢失已收集的数据
    # 如果需要在 reset 时清空数据，子类可以设置为 False
    preserve_on_reset: bool = True

    def __init__(
        self,
        params: BaseMetricParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "",
    ) -> None:
        """
        初始化 Metric

        :param params: Metric 参数配置（dataclass 实例）
        :param statistics_config: 统计配置，如果为 None 则使用默认配置
        :param name: Metric 名称，用于统计结果的键名前缀
        """
        self.params = params
        self.name = name
        self.statistics_config = statistics_config or StatisticsConfig()
        # 原始数据存储：after_step 返回的值自动累积到这里
        self._data: list[float] = []

    def step(self, transition: StepTransition) -> None:
        """
        公共接口：处理一个 step 的数据采集

        框架应调用此方法，而不是直接调用 after_step。
        此方法会：
        1. 调用子类实现的 after_step() 获取数据值
        2. 如果返回值不为 None，自动存储到 _data 中

        :param transition: Step 转换数据结构
        """
        value = self.after_step(transition)
        if value is not None:
            self._data.append(value)

    @abstractmethod
    def after_step(self, transition: StepTransition) -> float | None:
        """
        每个 step 结束时调用，提取并返回一个数据值

        标准实现模式：
        - 从 transition 或环境中提取需要统计的数值
        - 返回该数值（float），如果不应该记录则返回 None
        - 返回 None 时，该值不会被存储到 _data 中

        :param transition: Step 转换数据结构，包含 step 的所有信息
        :return: 要统计的数据值，或 None 跳过本次记录
        """
        pass

    @abstractmethod
    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        """
        每个 episode 结束时调用

        :param episode_stats: 包含 episode 统计信息的字典
        """
        pass

    def compute_statistics(self) -> dict[str, Any]:
        """
        计算统计结果

        使用 statistics_dicts 函数计算统计指标。
        子类可以重写此方法以实现自定义统计逻辑。

        :return: 统计结果字典
        """
        if not self._data:
            return {}

        key_name = self.statistics_config.key_name or self.name or "metric"
        return statistics_dicts(
            data=self._data,
            key_name=key_name,
            choices=self.statistics_config.choices,
            freq_distribute_args=self.statistics_config.freq_distribute_args,
            freq_larger_than_args=self.statistics_config.freq_larger_than_args,
            freq_larger_than_percentage_args=self.statistics_config.freq_larger_than_percentage_args,
        )

    def result(self) -> dict[str, float | Any]:
        """
        获取当前 metric 的统计结果

        默认实现调用 compute_statistics()。
        子类可以重写此方法以实现自定义结果格式。

        :return: metric 结果字典
        """
        return self.compute_statistics()

    def reset(self) -> None:
        """
        重置内部状态

        清空存储的原始数据，用于下一轮 evaluation。
        如果 preserve_on_reset=True，则跳过数据清空（用于 episode-level metrics）。
        """
        if not self.preserve_on_reset:
            self._data.clear()

    def get_raw_data(self) -> list[float]:
        """
        获取原始数据

        :return: 存储的原始数据列表的副本
        """
        return self._data.copy()


# ==============================================
# 【Rank 分组 Metric 基类】
# ==============================================


class RankGroupedMetric(BaseMetric):
    """
    支持按 rank 分组的 Metric 基类

    继承此类的 Metric 可以按 rank 分组统计，每组独立计算统计指标。
    适用于需要区分不同负载/参数组合的场景（如 Load_add_small vs Load_add_large）。

    设计原则：
    - 消除特殊情况：分组逻辑统一在基类处理，子类只需实现 after_step
    - 数据驱动：每组数据独立存储，统计计算统一接口
    - 配置简洁：通过 RankGroup 声明分组规则，无需修改子类

    使用示例：
        class GroupedPackageAngleMetric(RankGroupedMetric, MultiWalkerBaseMetric):
            def after_step(self, transition) -> float | None:
                # 同原有 PackageAngleMetric 的实现
                ...

        配置：
            params = RankGroupedMetricParams(
                groups=[
                    RankGroup(name="small", ranks=[0, 1, 2, 3, 4]),
                    RankGroup(name="large", ranks=[6, 7, 8, 9]),
                ],
                include_overall=True,
            )
    """

    def __init__(
        self,
        params: RankGroupedMetricParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "",
    ) -> None:
        """
        初始化 RankGroupedMetric

        :param params: 分组 Metric 参数配置（必须提供）
        :param statistics_config: 统计配置，如果为 None 则使用默认配置
        :param name: Metric 名称，用于统计结果的键名前缀
        """
        if params is None:
            raise ValueError(
                "RankGroupedMetric requires RankGroupedMetricParams. "
                "Please provide params with groups configuration."
            )

        # 调用父类初始化（不传 params，因为父类期望 BaseMetricParams）
        super().__init__(
            params=None,  # RankGroupedMetric 不使用父类的 params
            statistics_config=statistics_config,
            name=name,
        )

        # 存储分组参数
        self._grouped_params = params
        self._groups = params.groups
        self._include_overall = params.include_overall

        # 初始化分组数据存储
        self._group_data: dict[str, list[float]] = {
            group.name: [] for group in self._groups
        }

        # 构建 rank → group_name 映射（用于快速查找）
        self._rank_to_group: dict[int, str] = {}
        for group in self._groups:
            for rank in group.ranks:
                if rank in self._rank_to_group:
                    raise ValueError(
                        f"Rank {rank} is duplicated in multiple groups. "
                        f"Each rank should belong to only one group."
                    )
                self._rank_to_group[rank] = group.name

    def step(self, transition: StepTransition) -> None:
        """
        公共接口：处理一个 step 的数据采集（分组版本）

        覆写父类方法，根据 rank 将数据存储到对应分组。

        :param transition: Step 转换数据结构
        """
        rank = transition.env.env_rank
        value = self.after_step(transition)

        if value is not None:
            # 存储到对应分组
            if rank in self._rank_to_group:
                group_name = self._rank_to_group[rank]
                self._group_data[group_name].append(value)

            # 同时存储到总体（可选）
            if self._include_overall:
                self._data.append(value)

    def compute_statistics(self) -> dict[str, Any]:
        """
        计算统计结果（分组版本）

        对每个分组独立计算统计指标，然后合并结果。

        :return: 统计结果字典，键名为 "{metric_name}_{group_name}_{stat_type}"
        """
        result: dict[str, Any] = {}

        # ════════════════════════════════════════════════════════════════
        # 分组统计
        # ════════════════════════════════════════════════════════════════
        for group_name, data in self._group_data.items():
            if data:
                # 使用 "{metric_name}_{group_name}" 作为 key_name
                group_key_name = f"{self.name}_{group_name}"
                group_stats = statistics_dicts(
                    data=data,
                    key_name=group_key_name,
                    choices=self.statistics_config.choices,
                    freq_distribute_args=self.statistics_config.freq_distribute_args,
                    freq_larger_than_args=self.statistics_config.freq_larger_than_args,
                    freq_larger_than_percentage_args=self.statistics_config.freq_larger_than_percentage_args,
                )
                result.update(group_stats)

        # ════════════════════════════════════════════════════════════════
        # 总体统计（可选）
        # ════════════════════════════════════════════════════════════════
        if self._include_overall and self._data:
            key_name = self.statistics_config.key_name or self.name or "metric"
            overall_stats = statistics_dicts(
                data=self._data,
                key_name=key_name,
                choices=self.statistics_config.choices,
                freq_distribute_args=self.statistics_config.freq_distribute_args,
                freq_larger_than_args=self.statistics_config.freq_larger_than_args,
                freq_larger_than_percentage_args=self.statistics_config.freq_larger_than_percentage_args,
            )
            result.update(overall_stats)

        return result

    def reset(self) -> None:
        """
        重置内部状态（分组版本）

        清空所有分组的数据存储，用于下一轮 evaluation。
        """
        if not self.preserve_on_reset:
            self._data.clear()
            for group_name in self._group_data:
                self._group_data[group_name].clear()

    def get_raw_data(self) -> list[float]:
        """
        获取原始数据（总体）

        :return: 存储的原始数据列表的副本（总体数据）
        """
        return self._data.copy()

    def get_group_raw_data(self, group_name: str) -> list[float]:
        """
        获取指定分组的原始数据

        :param group_name: 分组名称
        :return: 指定分组的原始数据列表的副本
        """
        if group_name not in self._group_data:
            raise ValueError(
                f"Group '{group_name}' not found. Available: {list(self._group_data.keys())}"
            )
        return self._group_data[group_name].copy()


@dataclass
class MetricSpec:
    """
    Metric 配置规范

    描述一个 metric 的配置信息：
    - name: 逻辑名称（用于日志/显示）
    - impl_id: 注册表中的 ID（字符串，支持 Hydra 序列化）
    - params: 构造参数（dataclass 实例）
    - wandb_summary: Wandb 指标 summary 类型（可选，优先级最高）
    - grouped_params: 分组参数配置（可选，如果提供则启用分组功能）
    """

    name: str
    impl_id: str
    params: BaseMetricParams | None = None
    wandb_summary: WandbSummaryType | None = None
    grouped_params: RankGroupedMetricParams | None = None

    def build(self) -> BaseMetric:
        """
        构造 metric 实例

        从注册表查找类，如果存在 override，会自动使用替换类。
        如果提供了 grouped_params，则使用 GroupedMetricAdapter 包装基础 metric。

        :return: Metric 实例
        """
        # 检查 ID 是否注册
        if self.impl_id not in METRIC_REGISTRY:
            raise ValueError(
                f"Metric '{self.impl_id}' not found. "
                f"Available: {list(METRIC_REGISTRY.keys())}"
            )

        # 获取类并解析 override
        cls = METRIC_REGISTRY[self.impl_id]
        resolved_cls = resolve_class(cls)

        # 构建基础 metric 实例
        # 让 dataclass 自然报错，不做显式验证
        if self.params is None:
            base_metric = resolved_cls()
        else:
            base_metric = resolved_cls(self.params)

        # 如果提供了分组参数，使用 GroupedMetricAdapter 包装
        if self.grouped_params is not None:
            # 延迟导入避免循环依赖
            from mmarl.framework.core.env.plugins.core.metrics.grouped_adapter import (
                GroupedMetricAdapter,
            )

            return GroupedMetricAdapter(
                inner_metric=base_metric,
                grouped_params=self.grouped_params,
                name=self.name,
            )

        return base_metric


# ==============================================
# 【Metric Registry】
# ==============================================

METRIC_REGISTRY: dict[str, Type[BaseMetric]] = {}
