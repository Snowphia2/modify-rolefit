"""
MMARLEnvInterfaceWithPluginsBase：带 Hook 功能的 MMARLEnvInterfaceBase 增强版

设计原则：
- 继承 MMARLEnvInterfaceBase，提供 Event/Playbook/Metric 的组合式实现
- 子类只需多继承此类和具体的 EnvInterface 即可获得 hook 功能
- 不使用 Mixin 模式，避免 **kwargs 传递参数的复杂性
"""

from typing import TYPE_CHECKING, cast, Any

from mmarl.framework.core.env.interface_base import (
    MMARLEnvInterfaceBase,
    GeneralActionType,
    StepReturnType,
    ResetReturnType,
)
from mmarl.framework.core.env.plugins.core.metrics.base_metric import StepTransition
from common_logger import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
    from mmarl.framework.core.env.plugins.core.metrics import MetricSpec
    from mmarl.framework.core.env.plugins.core.events import BaseEvent
    from mmarl.framework.core.env.plugins.core.playbooks import BasePlaybook
    from mmarl.framework.core.env.plugins.core.metrics import BaseMetric


class MMARLEnvInterfaceWithPluginsBase(MMARLEnvInterfaceBase):
    """
    带 Hook 功能的 MMARLEnvInterfaceBase 增强版

    提供 Event、Playbook、Metric 的组合式实现。
    子类只需多继承此类和具体的 EnvInterface 即可获得 hook 功能。

    使用方式：
        class MMARLXxxEnv(XxxEnvInterface, MMARLEnvInterfaceWithPluginsBase):
            def __init__(self, args, playbook_specs=None, metric_cfgs=None):
                MMARLEnvInterfaceWithPluginsBase.__init__(self, playbook_specs, metric_cfgs)
                XxxEnvInterface.__init__(self, args)
    """

    def __init__(
        self,
        playbook_specs: list["PlaybookSpec"] | None = None,
        metric_cfgs: list["MetricSpec"] | None = None,
    ):
        """
        初始化 MMARLEnvInterfaceWithPluginsBase

        只初始化 hook 相关的属性，不调用 super().__init__()。
        MMARLEnvInterfaceBase.__init__() 由 EnvInterface 负责调用。

        :param playbook_specs: Playbook 配置列表（可选）
        :param metric_cfgs: Metric 配置列表（可选）
        """
        logger.debug("MMARLEnvInterfaceWithPluginsBase.__init__ 被调用")
        logger.debug("playbook_specs=%s", playbook_specs)
        logger.debug("hasattr(self, '_events')=%s", hasattr(self, "_events"))

        # 检查是否已经初始化过 hook 相关属性（防止重复初始化）
        if hasattr(self, "_events"):
            logger.debug("✗ _events 已存在，跳过初始化！")
            return

        logger.debug("✓ 开始初始化 hook 属性")

        # 初始化 hook 相关的属性
        self._events: list["BaseEvent"] = []
        self._playbooks: list["BasePlaybook"] = []
        self._metrics: list["BaseMetric"] = []

        # eval_once 模式标志（只收集第一个 episode 的数据）
        self._eval_once_mode: bool = False
        self._first_episode_done: bool = False

        # ════════════════════════════════════════════════════════════════
        # 全局步数追踪（用于课程学习）
        # ════════════════════════════════════════════════════════════════
        self._episode_count = 0  # 累计完成的 episode 数量
        self._n_rollout_threads = 1  # 并行环境数量，从配置中获取

        # 从 playbook_specs 提取 events
        if playbook_specs:
            logger.debug("✓ 有 playbook_specs，共 %d 个", len(playbook_specs))
            for playbook_spec in playbook_specs:
                playbook = playbook_spec.build()
                logger.debug("   构建 playbook: %s", playbook.name)
                self._playbooks.append(playbook)
                # 从 playbook 提取 events
                event_specs = playbook.get_events()
                for event_spec in event_specs:
                    self._events.append(event_spec.build())
            logger.debug("✓ playbooks 初始化完成，共 %d 个", len(self._playbooks))
        else:
            logger.debug("✗ playbook_specs 为空或 None")

        # 初始化 metrics
        if metric_cfgs:
            for metric_spec in metric_cfgs:
                metric = metric_spec.build()
                if metric is not None:
                    self._metrics.append(metric)

    def step(self, actions: list[GeneralActionType]) -> StepReturnType:
        """
        执行 step，注入所有 hook

        Hook 执行顺序：
        1. Event.before_step
        2. Playbook.before_step
        3. 核心 step（由 EnvInterface 实现）
        4. Event.after_step
        5. Playbook.after_step
        6. Metric.step
        """
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 估算全局步数（episode × episode_length × n_threads）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        estimated_global_step = (
            self._episode_count * self.max_cycles * self._n_rollout_threads
        )

        ctx = {
            "step": self.cur_step,
            "env_rank": self.env_rank,
            "estimated_global_step": estimated_global_step,
        }

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # before_step hooks
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        for event in self._events:
            event.before_step(self, actions, ctx)
        for playbook in self._playbooks:
            playbook.before_step(self, actions, ctx)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 核心 step（由 EnvInterface 实现）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        result = super().step(actions)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # after_step hooks
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 构建 transition 数据结构
        if TYPE_CHECKING:
            env: "MMARLEnvInterfaceBase" = cast("MMARLEnvInterfaceBase", self)
        else:
            env = self

        transition = StepTransition(
            observations=result[0],
            share_observations=result[1],
            rewards=result[2],
            dones=result[3],
            infos=result[4],
            action_available=result[5],
            env=env,
        )

        # Event.after_step
        transition_dict = {
            "observations": result[0],
            "share_observations": result[1],
            "rewards": result[2],
            "dones": result[3],
            "infos": result[4],
            "action_available": result[5],
            "env": self,
        }
        for event in self._events:
            event.after_step(self, transition_dict, ctx)

        # Playbook.after_step
        for playbook in self._playbooks:
            playbook.after_step(self, transition_dict, ctx)

        # Metric.step（eval_once 模式下，第一个 episode 结束后不再收集）
        if not (self._eval_once_mode and self._first_episode_done):
            for metric in self._metrics:
                metric.step(transition)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 刷新 observations（after_step 可能修改了环境状态）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # MAPDN 已禁用此功能，防止 obs/reward 时序错位导致 advantages 全 0
        result = self._refresh_observations_if_needed(result)

        # 检测 episode 是否结束
        if any(result[3]):  # dones 中有 True
            # 构建 episode_stats
            # 1. 通用字段（所有环境都有）
            episode_stats = {
                "step": self.cur_step,
                "max_cycles": self.max_cycles,
                "dones": result[3],
            }

            # 2. 环境特定字段（通过虚方法扩展）
            env_specific_stats = self._build_env_specific_episode_stats(ctx)
            episode_stats.update(env_specific_stats)

            # eval_once 模式：只在第一个 episode 时调用 on_episode_end
            if not (self._eval_once_mode and self._first_episode_done):
                for metric in self._metrics:
                    metric.on_episode_end(episode_stats)

            # eval_once 模式：标记第一个 episode 已完成
            if self._eval_once_mode:
                self._first_episode_done = True

        return result

    def _build_env_specific_episode_stats(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """
        构建环境特定的 episode 统计信息（子类可覆写）

        默认返回空字典。子类可以覆写此方法以添加环境特定的统计信息。

        :param ctx: 上下文信息（包含 step、env_rank 等）
        :return: 环境特定的 episode 统计信息字典
        """
        return {}

    def _refresh_observations_if_needed(self, result: StepReturnType) -> StepReturnType:
        """
        刷新 observations（子类可覆写）

        默认不刷新。如果 after_step hooks 修改了环境状态，
        子类应覆写此方法重新获取 observations。

        :param result: step 返回的结果元组
        :return: 可能更新了 observations 的结果元组
        """
        return result

    def reset(self) -> ResetReturnType:
        """
        执行 reset，注入所有 hook

        Hook 执行顺序：
        1. Event.on_reset（在底层 reset 之前，用于动态设置地形等）
        2. Playbook.on_reset（在底层 reset 之前）
        3. 核心 reset（由 EnvInterface 实现）
        4. Metric.reset
        """
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 累计 episode 数量（用于全局步数估算）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        self._episode_count += 1

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # on_reset hooks（在底层 reset 之前调用，用于动态设置地形配置）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

        ctx = {
            "step": 0,
            "env_rank": self.env_rank,
            "episode_count": self._episode_count,  # 累计 episode 数量（从 1 开始）
        }
        # print(f"[DEBUG MMARLEnvInterfaceWithPluginsBase.reset] 准备调用 on_reset hooks", flush=True)
        # print(f"[DEBUG MMARLEnvInterfaceWithPluginsBase.reset]   ctx={ctx}", flush=True)
        # print(f"[DEBUG MMARLEnvInterfaceWithPluginsBase.reset]   len(self._events)={len(self._events)}", flush=True)
        # print(f"[DEBUG MMARLEnvInterfaceWithPluginsBase.reset]   len(self._playbooks)={len(self._playbooks)}", flush=True)

        for event in self._events:
            # print(
            #     f"[DEBUG MMARLEnvInterfaceWithPluginsBase.reset]   调用 event.on_reset: {event}",
            #     flush=True,
            # )
            event.on_reset(self, ctx)
        for playbook in self._playbooks:
            # print(
            #     f"[DEBUG MMARLEnvInterfaceWithPluginsBase.reset]   调用 playbook.on_reset: {playbook.name}",
            #     flush=True,
            # )
            playbook.on_reset(self, ctx)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 核心 reset（由 EnvInterface 实现）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        result = super().reset()

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # Metric reset
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 默认 preserve_on_reset=True，所以 reset() 不会清空数据
        # eval_once 模式下，第一个 episode 结束后不重置 metrics（保留数据）
        if not (self._eval_once_mode and self._first_episode_done):
            for metric in self._metrics:
                metric.reset()

        return result

    def set_n_rollout_threads(self, n_threads: int) -> None:
        """
        设置并行环境数量（用于全局步数估算）

        应在环境创建后立即调用（在 InterfaceFactory 中）。

        :param n_threads: 并行环境数量
        """
        self._n_rollout_threads = n_threads

    def set_eval_once_mode(self, enabled: bool = True) -> None:
        """
        设置 eval_once 模式

        在 eval_once 模式下，只收集第一个 episode 的 metrics 数据。

        :param enabled: 是否启用 eval_once 模式
        """
        self._eval_once_mode = enabled
        self._first_episode_done = False

    def get_metrics_results(self) -> dict[str, Any]:
        """
        获取所有 metric 的统计结果

        用于在 eval 结束后收集所有 metric 的结果，以便 log 到 wandb。

        :return: 包含所有 metric 结果的字典，键名来自 metric.result()
        """
        results: dict[str, Any] = {}
        for metric in self._metrics:
            metric_result = metric.result()
            if metric_result:
                # result() 已包含正确的 key（带 name 前缀），直接合并
                results.update(metric_result)
        return results

    def get_time_series_metrics_data(self) -> dict[str, dict[int, float]]:
        """
        获取所有 TimeSeries Metric 的时序数据

        用于在 eval 结束后收集 TimeSeries Metric 的时序数据，用于绘图和分析。

        :return: metric_name -> (step -> value) 的字典
        """
        from mmarl.framework.core.env.plugins.core.metrics.time_series_metric import TimeSeriesMetric
        from mmarl.framework.core.env.plugins.core.metrics.grouped_adapter import GroupedMetricAdapter

        results: dict[str, dict[int, float]] = {}

        for metric in self._metrics:
            # 情况1：直接的 TimeSeriesMetric
            if isinstance(metric, TimeSeriesMetric):
                ts_data = metric.get_time_series_data()
                if ts_data:
                    results[metric.name] = ts_data
            # 情况2：GroupedMetricAdapter 包装的 TimeSeriesMetric
            elif isinstance(metric, GroupedMetricAdapter):
                inner_metric = metric._inner
                if isinstance(inner_metric, TimeSeriesMetric):
                    ts_data = inner_metric.get_time_series_data()
                    if ts_data:
                        results[metric.name] = ts_data

        return results
