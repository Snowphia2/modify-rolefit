"""
MAPDN Transient Interface

继承 MapdnEnvInterface，注入暂态判定和奖励整形逻辑。
"""

from collections import deque
from typing import Any, TYPE_CHECKING

import numpy as np
import gymnasium as gym

from mmarl.framework.core.env.plugins.core.overrides.override import override_candidate
from mmarl.framework.envs.mapdn.harl.mapdn_interface import MapdnEnvInterface
from mmarl.framework.core.env import (
    GeneralObsType,
    GeneralActionType,
    GeneralShareObservationType,
    ActionAvailableType,
)
from mmarl.framework.core.env.components.transient import (
    TransientDetector,
    PhaseAdaptiveRewardShaper,
    TransientDetectorConfig,
    PhaseAdaptiveRewardConfig,
)

if TYPE_CHECKING:
    from mmarl_custom.customized_envs.mapdn_transient.exp_config import (
        MapdnTransientEnvConfig,
    )


@override_candidate(MapdnEnvInterface)
class MapdnTransientInterface(MapdnEnvInterface):
    """
    MAPDN 暂态接口

    在标准 MAPDN 接口基础上：
    1. 维护电压历史队列，计算一阶/二阶导数
    2. 使用 TransientDetector 判定系统阶段
    3. 使用 PhaseAdaptiveRewardShaper 计算附加奖励
    4. 扩展观测空间（可选）
    """

    # ════════════════════════════════════════════════════════════════
    # 暂态框架属性
    # ════════════════════════════════════════════════════════════════
    _detector: TransientDetector
    _reward_shaper: PhaseAdaptiveRewardShaper
    _voltage_history: deque[float]  # 全局平均电压历史
    _dv_history: deque[float]  # 电压导数历史
    _current_phase: int  # 当前阶段编码
    _transient_reward_enabled: bool
    _extended_obs_enabled: bool

    def __init__(self, cfg: "MapdnTransientEnvConfig"):
        """
        初始化 MAPDN 暂态接口

        :param cfg: 环境配置对象（包含暂态框架配置）
        """
        # ════════════════════════════════════════════════════════════════
        # 提取暂态配置
        # ════════════════════════════════════════════════════════════════
        transient_cfg = self._extract_transient_config(cfg)

        detector_config = transient_cfg.get(
            "detector_config", TransientDetectorConfig()
        )
        reward_config = transient_cfg.get("reward_config", PhaseAdaptiveRewardConfig())
        self._transient_reward_enabled = transient_cfg.get("reward_enabled", True)
        self._extended_obs_enabled = transient_cfg.get("extended_obs_enabled", True)

        # ════════════════════════════════════════════════════════════════
        # 初始化暂态组件
        # ════════════════════════════════════════════════════════════════
        self._detector = TransientDetector(detector_config)
        self._reward_shaper = PhaseAdaptiveRewardShaper(reward_config)

        # 历史队列（使用探测器的窗口大小）
        window_size = detector_config.window_size
        self._voltage_history = deque(maxlen=window_size)
        self._dv_history = deque(maxlen=window_size)
        self._current_phase = -1  # initializing

        # ════════════════════════════════════════════════════════════════
        # 调用父类初始化
        # ════════════════════════════════════════════════════════════════
        super().__init__(cfg)

    def _extract_transient_config(self, cfg: Any) -> dict[str, Any]:
        """
        从配置中提取暂态框架配置

        :param cfg: 环境配置对象
        :return: 暂态配置字典
        """
        # 尝试从 cfg 对象直接获取
        if hasattr(cfg, "transient_detector_config"):
            return {
                "detector_config": cfg.transient_detector_config,
                "reward_config": getattr(
                    cfg, "transient_reward_config", PhaseAdaptiveRewardConfig()
                ),
                "reward_enabled": getattr(cfg, "transient_reward_enabled", True),
                "extended_obs_enabled": getattr(cfg, "extended_obs_enabled", True),
            }

        # 尝试从 to_harl_env_args 返回的 dict 中获取
        if hasattr(cfg, "to_harl_env_args"):
            env_args = cfg.to_harl_env_args()
            if "_mmarl_transient" in env_args:
                return env_args["_mmarl_transient"]

        # 默认配置
        return {}

    # ════════════════════════════════════════════════════════════════
    # 重写 step：注入暂态逻辑
    # ════════════════════════════════════════════════════════════════

    def step(
        self, actions: list[GeneralActionType]
    ) -> tuple[
        list[GeneralObsType],
        list[GeneralShareObservationType],
        list[list[float]],
        list[bool],
        list[dict[str, Any]],
        list[ActionAvailableType] | None,
    ]:
        """
        环境步进（带暂态逻辑）

        1. 调用父类 step 获取原始结果
        2. 从 root_env 提取电压数据
        3. 更新历史队列，计算导数
        4. 调用探测器判定阶段
        5. 计算附加奖励并叠加
        6. 扩展观测（可选）
        """
        # 调用父类 step
        obs, share_obs, rewards, dones, infos, avail_actions = super().step(actions)

        # ════════════════════════════════════════════════════════════════
        # 提取电压数据
        # ════════════════════════════════════════════════════════════════
        current_voltage = self._get_mean_voltage()

        # 计算导数
        if len(self._voltage_history) > 0:
            dv = current_voltage - self._voltage_history[-1]
        else:
            dv = 0.0

        # 更新历史
        self._voltage_history.append(current_voltage)
        self._dv_history.append(dv)

        # ════════════════════════════════════════════════════════════════
        # 判定阶段
        # ════════════════════════════════════════════════════════════════
        phase = self._detector.detect(
            list(self._voltage_history),
            list(self._dv_history),
        )
        self._current_phase = self._detector.phase_to_code(phase)

        # ════════════════════════════════════════════════════════════════
        # 计算附加奖励
        # ════════════════════════════════════════════════════════════════
        if self._transient_reward_enabled:
            phase_reward = self._reward_shaper.compute(
                self._current_phase,
                list(self._voltage_history),
                list(self._dv_history),
            )
            # 叠加到所有智能体的奖励上（保持原始奖励结构）
            rewards = [[r_i + phase_reward for r_i in r] for r in rewards]

        # ════════════════════════════════════════════════════════════════
        # 扩展观测（可选）
        # ════════════════════════════════════════════════════════════════
        if self._extended_obs_enabled:
            obs = self._extend_observations(obs, current_voltage, dv)

        # ════════════════════════════════════════════════════════════════
        # 添加阶段信息到 info
        # ════════════════════════════════════════════════════════════════
        for info in infos:
            info["transient_phase"] = phase
            info["transient_phase_code"] = self._current_phase
            info["mean_voltage"] = current_voltage
            info["voltage_derivative"] = dv

        return obs, share_obs, rewards, dones, infos, avail_actions

    # ════════════════════════════════════════════════════════════════
    # 重写 reset：清空历史队列
    # ════════════════════════════════════════════════════════════════

    def reset(
        self,
    ) -> tuple[
        list[GeneralObsType],
        list[GeneralShareObservationType],
        list[ActionAvailableType] | None,
    ]:
        """
        重置环境（带暂态逻辑）
        """
        # 清空历史队列
        self._voltage_history.clear()
        self._dv_history.clear()
        self._current_phase = -1

        # 调用父类 reset
        obs, share_obs, avail_actions = super().reset()

        # 初始化电压历史
        current_voltage = self._get_mean_voltage()
        self._voltage_history.append(current_voltage)
        self._dv_history.append(0.0)

        # 扩展观测（可选）
        if self._extended_obs_enabled:
            obs = self._extend_observations(obs, current_voltage, 0.0)

        return obs, share_obs, avail_actions

    # ════════════════════════════════════════════════════════════════
    # 辅助方法
    # ════════════════════════════════════════════════════════════════

    def _get_mean_voltage(self) -> float:
        """
        获取当前平均电压（标幺值）

        从 root_env.last_v 提取所有母线的电压并计算平均值。
        """
        try:
            # root_env.last_v 包含所有母线的电压标幺值
            vm_pu = self.root_env.last_v
            return float(np.mean(vm_pu))
        except (AttributeError, TypeError):
            return 1.0  # 默认值

    def _extend_observations(
        self,
        obs: list[GeneralObsType],
        voltage: float,
        dv: float,
    ) -> list[GeneralObsType]:
        """
        扩展观测空间

        在原始观测后添加：
        - 当前电压（归一化到 [-1, 1]）
        - 电压导数（归一化）
        - 阶段编码（0/1/2/-1）
        """
        # 归一化电压：(V - 1.0) / 0.05 将 [0.95, 1.05] 映射到 [-1, 1]
        v_normalized = (voltage - 1.0) / 0.05

        # 归一化导数：假设最大变化率为 0.01 pu/step
        dv_normalized = dv / 0.01

        # 阶段编码归一化：
        #   initializing (-1) -> -0.5
        #   steady (0) -> 0.0
        #   transient (1) -> 0.5
        #   collapse (2) -> 1.0
        phase_normalized = self._current_phase / 2.0

        # 创建扩展向量
        extension = np.array(
            [v_normalized, dv_normalized, phase_normalized],
            dtype=np.float32,
        )

        # 扩展每个智能体的观测
        extended_obs = []
        for o in obs:
            o_array = np.asarray(o, dtype=np.float32).flatten()
            extended = np.concatenate([o_array, extension])
            extended_obs.append(extended)

        return extended_obs

    # ════════════════════════════════════════════════════════════════
    # 重写观测空间（如果启用扩展观测）
    # ════════════════════════════════════════════════════════════════

    def get_single_observation_space(self, agent: str) -> gym.spaces.Box:
        """获取单个智能体的观测空间"""
        base_space = super().get_single_observation_space(agent)

        if not self._extended_obs_enabled:
            return base_space

        # 扩展观测空间：原始维度 + 3 (voltage, dv, phase)
        extended_low = np.concatenate(
            [
                base_space.low.flatten(),
                np.array([-np.inf, -np.inf, -1.0], dtype=np.float32),
            ]
        )
        extended_high = np.concatenate(
            [
                base_space.high.flatten(),
                np.array([np.inf, np.inf, 1.0], dtype=np.float32),
            ]
        )

        return gym.spaces.Box(
            low=extended_low,
            high=extended_high,
            dtype=np.float32,
        )
