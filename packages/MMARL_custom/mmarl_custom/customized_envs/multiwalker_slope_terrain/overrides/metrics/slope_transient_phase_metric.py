"""
斜坡地形暂态阶段判定 Metric

利用 info 中的历史数据进行判定，将结果写入 root_env.system_phase_code。
使用 slope 专用的 detector 和 config。
"""

from typing import TYPE_CHECKING, Any

from mmarl.framework.envs.multiwalker.mmarl.metrics import (
    MultiWalkerBaseMetric,
    MultiWalkerStepTransition,
)
from common_logger import get_logger

from ..phase.detector import TransientDetector
from ..phase.config import get_transient_config

logger = get_logger(__name__)

if TYPE_CHECKING:
    pass


class SlopeTransientPhaseMetric(MultiWalkerBaseMetric):
    """
    斜坡地形暂态阶段判定 Metric

    利用 info 中的历史数据进行判定，将结果写入 root_env.system_phase_code。
    不记录指标值，仅作为副作用更新系统阶段。
    使用 slope 专用的 detector 和 config，便于后续独立微调。
    """

    def __init__(self, params=None):
        """
        初始化 Metric

        :param params: Metric 参数（未使用）
        """
        super().__init__(params)

        # 创建判定器（使用 slope 专用配置）
        config = get_transient_config("multiwalker")
        self.detector = TransientDetector(config)
        # 启用调试模式（返回中间值）
        self.detector._debug_mode = True
        # 强制输出 steady 阶段（phase_code = 0），跳过判定逻辑
        self.detector._force_phase = "steady"

        # 阶段到编码的映射
        self.phase_to_code = {
            "steady": 0,
            "transient": 1,
            "collapse": 2,
            "initializing": 0,
        }

    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
        """
        每步后判定系统阶段并更新 root_env

        :param transition: 步骤转换信息
        :return: None（不记录指标）
        """
        # 从 info 获取窗口数据
        if not transition.infos:
            logger.warning(
                "[SlopeTransientPhaseMetric.after_step] transition.infos 为空，跳过阶段判定"
            )
            return None

        info = transition.infos[0]  # 取第一个 agent 的 info
        angle_history = info.get("angle_history", [])
        velocity_history = info.get("velocity_history", [])

        # 如果 info 中没有历史数据，尝试直接从 root_env 读取
        if not angle_history or not velocity_history:
            # 检查 root_env 是否有历史数据属性（支持 MultiWalkerEnv 及其子类）
            if hasattr(transition.env.root_env, "angle_history"):
                angle_history = transition.env.root_env.angle_history.copy()  # type: ignore[attr-defined]
            if hasattr(transition.env.root_env, "velocity_history"):
                velocity_history = transition.env.root_env.velocity_history.copy()  # type: ignore[attr-defined]

        # 判定阶段（使用改进算法，调试模式返回字典）
        result = self.detector.detect(angle_history, velocity_history)

        # 更新 root_env 状态（副作用）
        # 类型检查：确保是自定义的 MultiWalkerEnv（slope 专用）
        from ..slope_env import MultiWalkerEnv, NoOutageMultiWalkerEnv

        if isinstance(
            transition.env.root_env, (MultiWalkerEnv, NoOutageMultiWalkerEnv)
        ):
            if isinstance(result, dict):
                # 调试模式：保存中间值到 root_env
                phase = result["phase"]
                transition.env.root_env._phase_debug_info = result  # type: ignore[attr-defined]
                transition.env.root_env.system_phase_code = self.phase_to_code[phase]  # type: ignore[attr-defined]
            else:
                # 正常模式（向后兼容）
                phase = result
                transition.env.root_env.system_phase_code = self.phase_to_code[phase]  # type: ignore[attr-defined]

        # 不记录指标，返回 None
        logger.debug("[SlopeTransientPhaseMetric.after_step] 方法执行完成，返回 None")
        return None

    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        """
        Episode 结束时不做特殊处理

        :param episode_stats: 包含 episode 统计信息的字典
        """
        pass
