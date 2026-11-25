"""
GroupedMetricAdapter：通用分组 Metric 适配器

通过组合模式包装任意 BaseMetric，为其添加按 rank 分组的能力。
这样可以让任意 Metric 都支持分组功能，无需为每个 Metric 创建专门的 Grouped 版本。

设计原则：
- 组合优于继承：通过组合而非继承扩展功能，符合开闭原则
- 消除重复：复用 RankGroupedMetric 的分组逻辑，避免重复实现
- 配置简洁：通过 MetricSpec.grouped_params 声明式启用分组

使用示例：
    # 在 MetricSpec 中启用分组
    MetricSpec(
        name="package_angle",
        impl_id="multiwalker.package_angle",
        grouped_params=RankGroupedMetricParams(
            groups=[
                RankGroup(name="small", ranks=[0, 1, 2, 3, 4]),
                RankGroup(name="large", ranks=[6, 7, 8, 9, 10]),
            ],
            include_overall=True,
        ),
    )
"""

from typing import Any

from mmarl.framework.core.env.plugins.core.metrics.base_metric import (
    BaseMetric,
    RankGroupedMetricParams,
    StepTransition,
)
from mmarl.framework.core.env.plugins.core.metrics.statistics import statistics_dicts


class GroupedMetricAdapter(BaseMetric):
    """
    分组 Metric 适配器

    通过组合模式包装任意 BaseMetric，为其添加按 rank 分组的能力。
    复用 RankGroupedMetric 的分组逻辑，但通过组合而非继承实现。

    设计亮点：
    - 委托给内部 metric 的 after_step() 提取数据
    - 复用 RankGroupedMetric 的数据存储和统计逻辑
    - 支持任意 BaseMetric，包括有状态的 metric（如 DeltaAngleMetric）
    """

    def __init__(
        self,
        inner_metric: BaseMetric,
        grouped_params: RankGroupedMetricParams,
        name: str = "",
    ) -> None:
        """
        初始化 GroupedMetricAdapter

        :param inner_metric: 被包装的内部 Metric 实例
        :param grouped_params: 分组参数配置（必须提供）
        :param name: Metric 名称，用于统计结果的键名前缀
        """
        if grouped_params is None:
            raise ValueError(
                "GroupedMetricAdapter requires RankGroupedMetricParams. "
                "Please provide grouped_params with groups configuration."
            )

        # 调用父类初始化（不传 params，因为适配器不使用 BaseMetricParams）
        super().__init__(
            params=None,
            statistics_config=inner_metric.statistics_config,
            name=name or inner_metric.name,
        )

        # 存储内部 metric 和分组参数
        self._inner = inner_metric
        self._grouped_params = grouped_params
        self._groups = grouped_params.groups
        self._include_overall = grouped_params.include_overall

        # 初始化分组数据存储（复用 RankGroupedMetric 的逻辑）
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

        # 继承内部 metric 的其他属性
        self.wandb_summary = inner_metric.wandb_summary
        self.preserve_on_reset = inner_metric.preserve_on_reset

        # ════════════════════════════════════════════════════════════════
        # Episode-level metric 支持
        # ════════════════════════════════════════════════════════════════
        # 记录当前 episode 的 rank（用于 on_episode_end 分组）
        self._current_rank: int | None = None
        # 记录内部 metric 的 _data 长度（用于检测 on_episode_end 中的新数据）
        self._inner_data_len_before_episode: int = 0

    def step(self, transition: StepTransition) -> None:
        """
        公共接口：处理一个 step 的数据采集（分组版本）

        委托给内部 metric 的 after_step() 提取数据，然后按 rank 分发到对应分组。
        同时记录当前 rank，供 episode-level metric 在 on_episode_end 中使用。

        :param transition: Step 转换数据结构
        """
        rank = transition.env.env_rank
        # 记录当前 rank（用于 episode-level metric 的 on_episode_end 分组）
        self._current_rank = rank

        # 委托给内部 metric 提取数据
        value = self._inner.after_step(transition)

        if value is not None:
            # Step-level metric：after_step 返回值不为 None
            # 存储到对应分组
            if rank in self._rank_to_group:
                group_name = self._rank_to_group[rank]
                self._group_data[group_name].append(value)

            # 同时存储到总体（可选）
            if self._include_overall:
                self._data.append(value)

        # 注意：对于有状态的 metric（如 DeltaAngleMetric），状态更新是在 after_step() 中完成的
        # 所以调用 after_step() 就足够了，既能获取数据值，又能更新内部状态

    def compute_statistics(self) -> dict[str, Any]:
        """
        计算统计结果（分组版本）

        对每个分组独立计算统计指标，然后合并结果。
        复用 RankGroupedMetric 的统计逻辑。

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

    def after_step(self, transition: StepTransition) -> float | None:
        """
        每个 step 结束时调用，提取并返回一个数据值

        委托给内部 metric 的 after_step()。
        注意：这个方法通常不会被直接调用，因为 step() 方法已经处理了分组逻辑。

        :param transition: Step 转换数据结构
        :return: 要统计的数据值，或 None 跳过本次记录
        """
        return self._inner.after_step(transition)

    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        """
        每个 episode 结束时调用

        对于 episode-level metric（after_step 返回 None，数据在 on_episode_end 中记录），
        需要在此处将内部 metric 的新数据分发到对应分组。

        :param episode_stats: 包含 episode 统计信息的字典
        """
        # 记录调用前内部 metric 的数据长度
        len_before = len(self._inner._data)

        # 委托给内部 metric 的 on_episode_end()
        self._inner.on_episode_end(episode_stats)

        # 检查内部 metric 是否在 on_episode_end 中添加了新数据
        # 这是 episode-level metric 的特征
        len_after = len(self._inner._data)
        if len_after > len_before and self._current_rank is not None:
            # Episode-level metric：将新数据分发到对应分组
            new_values = self._inner._data[len_before:len_after]
            rank = self._current_rank

            for value in new_values:
                # 存储到对应分组
                if rank in self._rank_to_group:
                    group_name = self._rank_to_group[rank]
                    self._group_data[group_name].append(value)

                # 同时存储到总体（可选）
                if self._include_overall:
                    self._data.append(value)

    def reset(self) -> None:
        """
        重置内部状态（分组版本）

        清空所有分组的数据存储，并重置内部 metric 的状态。

        :return: None
        """
        if not self.preserve_on_reset:
            self._data.clear()
            for group_name in self._group_data:
                self._group_data[group_name].clear()

        # 重置内部 metric 的状态
        self._inner.reset()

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
