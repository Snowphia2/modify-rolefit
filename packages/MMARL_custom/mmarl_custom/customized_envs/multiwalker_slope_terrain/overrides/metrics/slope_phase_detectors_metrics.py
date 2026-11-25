"""
斜坡地形 Phase Detector Metrics

为每个 detector 提供独立的 Metric，用于记录和调试各 detector 的 phase 判定结果。
结果写入 transition.env._debug_phase_* 字段，并返回数值编码便于记录。
"""

from typing import TYPE_CHECKING, Any, final

from mmarl.framework.envs.multiwalker.mmarl.metrics import (
    MultiWalkerBaseMetric,
    MultiWalkerStepTransition,
)
from common_logger import get_logger

from ..phase.config import get_transient_config, PhaseType
from ..phase.detector import TransientDetector
from ..phase.detectors import (
    TrendSteadyDetector,
    EnergySteadyDetector,
    VelocityZeroBiasDetector,
    CombinedSteadyDetector,
)

logger = get_logger(__name__)

if TYPE_CHECKING:
    pass


# ════════════════════════════════════════════════════════════════
# 基类：统一历史数据读取逻辑
# ════════════════════════════════════════════════════════════════


class BasePhaseDetectorMetric(MultiWalkerBaseMetric):
    """
    Phase Detector Metric 基类

    提供统一的历史数据读取逻辑，子类只需实现 detector 的创建和结果处理。
    """

    def __init__(self, params=None):
        """
        初始化 Metric

        :param params: Metric 参数（未使用）
        """
        super().__init__(params)

        # 阶段到编码的映射
        self.phase_to_code = {
            "steady": 0,
            "transient": 1,
            "collapse": 2,
            "initializing": 0,
        }

    def _get_history_data(
        self, transition: MultiWalkerStepTransition
    ) -> tuple[list[float], list[float]]:
        """
        从 transition 中提取角度和角速度历史数据

        :param transition: 步骤转换信息
        :return: (angle_history, velocity_history) 元组
        """
        angle_history: list[float] = []
        velocity_history: list[float] = []

        # 优先从 info 获取窗口数据
        if transition.infos:
            info = transition.infos[0]  # 取第一个 agent 的 info
            angle_history = info.get("angle_history", [])
            velocity_history = info.get("velocity_history", [])

        # 如果 info 中没有历史数据，尝试直接从 root_env 读取
        if not angle_history or not velocity_history:
            if hasattr(transition.env.root_env, "angle_history"):
                angle_history = transition.env.root_env.angle_history.copy()  # type: ignore[attr-defined]
            if hasattr(transition.env.root_env, "velocity_history"):
                velocity_history = transition.env.root_env.velocity_history.copy()  # type: ignore[attr-defined]

        return angle_history, velocity_history

    def _set_debug_phase(
        self,
        transition: MultiWalkerStepTransition,
        detector_name: str,
        phase: PhaseType,
    ) -> None:
        """
        设置 debug phase 字段到 transition.env

        :param transition: 步骤转换信息
        :param detector_name: detector 名称（用于字段名）
        :param phase: 判定的阶段
        """
        debug_field_name = f"_debug_phase_{detector_name}"
        setattr(transition.env, debug_field_name, phase)

    def _get_phase_code(self, phase: PhaseType) -> float:
        """
        获取阶段的数值编码

        :param phase: 阶段字符串
        :return: 数值编码
        """
        return float(self.phase_to_code.get(phase, 0))

    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        """
        Episode 结束回调

        该类仅做 step 级别的判定记录，无需额外处理。
        """
        return None


# ════════════════════════════════════════════════════════════════
# 具体实现：5 个 Detector Metrics
# ════════════════════════════════════════════════════════════════


@final
class SlopePhaseTransientMetric(BasePhaseDetectorMetric):
    """
    TransientDetector 的 Metric

    使用多稳态迁移版本的暂态判定器，记录判定结果到 _debug_phase_transient。
    """

    def __init__(self, params=None):
        super().__init__(params)
        config = get_transient_config("multiwalker")
        self.detector = TransientDetector(config)

    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
        """
        每步后判定系统阶段并记录

        :param transition: 步骤转换信息
        :return: phase 编码值
        """
        angle_history, velocity_history = self._get_history_data(transition)

        if not angle_history or not velocity_history:
            logger.debug(
                "[SlopePhaseTransientMetric.after_step] 历史数据为空，跳过阶段判定"
            )
            return None

        # 判定阶段
        result = self.detector.detect(angle_history, velocity_history)

        # 处理结果
        if isinstance(result, dict):
            phase = result["phase"]
        else:
            phase = result

        # 设置 debug 字段
        self._set_debug_phase(transition, "transient", phase)

        # 返回编码值
        return self._get_phase_code(phase)


@final
class SlopePhaseTrendMetric(BasePhaseDetectorMetric):
    """
    TrendSteadyDetector 的 Metric

    使用趋势平稳检测器，记录判定结果到 _debug_phase_trend。
    """

    def __init__(self, params=None):
        super().__init__(params)
        config = get_transient_config("multiwalker")
        self.detector = TrendSteadyDetector(config)

    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
        """
        每步后判定系统阶段并记录

        :param transition: 步骤转换信息
        :return: phase 编码值
        """
        angle_history, velocity_history = self._get_history_data(transition)

        if not angle_history or not velocity_history:
            logger.debug(
                "[SlopePhaseTrendMetric.after_step] 历史数据为空，跳过阶段判定"
            )
            return None

        # 判定阶段
        result = self.detector.detect(angle_history, velocity_history)

        # 处理结果
        if isinstance(result, dict):
            phase = result["phase"]
        else:
            phase = result

        # 设置 debug 字段
        self._set_debug_phase(transition, "trend", phase)

        # 返回编码值
        return self._get_phase_code(phase)


@final
class SlopePhaseEnergyMetric(BasePhaseDetectorMetric):
    """
    EnergySteadyDetector 的 Metric

    使用能量/波动一致性检测器，记录判定结果到 _debug_phase_energy。
    """

    def __init__(self, params=None):
        super().__init__(params)
        config = get_transient_config("multiwalker")
        self.detector = EnergySteadyDetector(config)

    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
        """
        每步后判定系统阶段并记录

        :param transition: 步骤转换信息
        :return: phase 编码值
        """
        angle_history, velocity_history = self._get_history_data(transition)

        if not angle_history or not velocity_history:
            logger.debug(
                "[SlopePhaseEnergyMetric.after_step] 历史数据为空，跳过阶段判定"
            )
            return None

        # 判定阶段
        result = self.detector.detect(angle_history, velocity_history)

        # 处理结果
        if isinstance(result, dict):
            phase = result["phase"]
        else:
            phase = result

        # 设置 debug 字段
        self._set_debug_phase(transition, "energy", phase)

        # 返回编码值
        return self._get_phase_code(phase)


@final
class SlopePhaseVelocityMetric(BasePhaseDetectorMetric):
    """
    VelocityZeroBiasDetector 的 Metric

    使用速度零偏置检测器，记录判定结果到 _debug_phase_velocity。
    """

    def __init__(self, params=None):
        super().__init__(params)
        config = get_transient_config("multiwalker")
        self.detector = VelocityZeroBiasDetector(config)

    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
        """
        每步后判定系统阶段并记录

        :param transition: 步骤转换信息
        :return: phase 编码值
        """
        angle_history, velocity_history = self._get_history_data(transition)

        if not angle_history or not velocity_history:
            logger.debug(
                "[SlopePhaseVelocityMetric.after_step] 历史数据为空，跳过阶段判定"
            )
            return None

        # 判定阶段
        result = self.detector.detect(angle_history, velocity_history)

        # 处理结果
        if isinstance(result, dict):
            phase = result["phase"]
        else:
            phase = result

        # 设置 debug 字段
        self._set_debug_phase(transition, "velocity", phase)

        # 返回编码值
        return self._get_phase_code(phase)


@final
class SlopePhaseCombinedMetric(BasePhaseDetectorMetric):
    """
    CombinedSteadyDetector 的 Metric

    使用组合稳态检测器（多指标 + 持续性），记录判定结果到 _debug_phase_combined。
    """

    def __init__(self, params=None):
        super().__init__(params)
        config = get_transient_config("multiwalker")
        self.detector = CombinedSteadyDetector(config)

    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
        """
        每步后判定系统阶段并记录

        :param transition: 步骤转换信息
        :return: phase 编码值
        """
        angle_history, velocity_history = self._get_history_data(transition)

        if not angle_history or not velocity_history:
            logger.debug(
                "[SlopePhaseCombinedMetric.after_step] 历史数据为空，跳过阶段判定"
            )
            return None

        # 判定阶段
        result = self.detector.detect(angle_history, velocity_history)

        # 处理结果
        if isinstance(result, dict):
            phase = result["phase"]
        else:
            phase = result

        # 设置 debug 字段
        self._set_debug_phase(transition, "combined", phase)

        # 返回编码值
        return self._get_phase_code(phase)
