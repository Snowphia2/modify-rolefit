"""
MAPDN 环境配置类

定义 MapdnEnvConfig，继承自 BaseEnvConfig，包含 MAPDN 环境的所有参数。
"""

from dataclasses import dataclass, field
from typing import Any, Union

from mmarl.framework.core.configs.configs import BaseEnvConfig
from mmarl.framework.core.configs.env_id import EnvId
from mmarl.framework.core.env.plugins.core.metrics import MetricSpec
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
from mmarl.framework.envs.mapdn.mmarl.metrics import (
    EpisodeTerminationParams,
    EarlyStopParams,
    EpisodeVoltageDeviationParams,
    VoltageDeviationParams,
    VoltageViolationParams,
    ReactivePowerParams,
    EpisodeRewardParams,
    EpisodeVoltageOutOfControlParams,
    EpisodeLowerVoltageViolationParams,
    EpisodeUpperVoltageViolationParams,
    EpisodeControllableRatioParams,
    EpisodeAverageVoltageParams,
    EpisodeMaxVoltageDropDeviationParams,
    EpisodeMaxVoltageRiseDeviationParams,
    EpisodeLineLossParams,
    EpisodeQLossParams,
    EpisodeDestroyParams,
)


@dataclass
class MapdnEnvConfig(BaseEnvConfig):
    """
    MAPDN 环境配置

    包含 MAPDN 电压控制环境的所有参数，以及 metric_cfgs 和 playbook_specs。
    参数说明参考 sources/skill/1.config/global/environment_parameters/defaults/default_mapdn.yaml。
    """

    env_id: EnvId = EnvId.MAPDN  # type: ignore[assignment]

    # ════════════════════════════════════════════════════════════════
    # 环境基础参数
    # ════════════════════════════════════════════════════════════════
    # voltage_barrier_type: 可选值 "l1", "l2", "bowl", "courant_beltrami", "bump"
    voltage_barrier_type: str = "bowl"
    voltage_weight: float = 1.0
    q_weight: float = 0.1
    line_weight: Union[float, None] = None
    dq_dv_weight: Union[float, None] = None
    history: int = 1
    pv_scale: float = 1.0
    demand_scale: float = 1.0
    state_space: list[str] = field(
        default_factory=lambda: ["pv", "demand", "reactive", "vm_pu", "va_degree"]
    )
    v_upper: float = 1.05
    v_lower: float = 0.95
    data_path: str = "./packages/MAPDN/mapdn/environments/var_voltage_control/data/"
    episode_limit: int = 240
    action_scale: Union[float, None] = None
    action_bias: Union[float, None] = None
    # mode: 可选值 "distributed", "decentralised"
    mode: Union[str, None] = "distributed"
    reset_action: bool = True
    seed: int = 42
    max_cycles: int = 240

    # ════════════════════════════════════════════════════════════════
    # 场景参数
    # ════════════════════════════════════════════════════════════════
    # scenario: 可选值 "case33_3min_final", "case141_3min_final", "case322_3min_final"
    scenario: str = "case33_3min_final"

    # ════════════════════════════════════════════════════════════════
    # 测试参数
    # ════════════════════════════════════════════════════════════════
    test_day: int = 180
    test_hour: int = 23
    test_quarter: int = 2

    # ════════════════════════════════════════════════════════════════
    # MMARL 扩展
    # ════════════════════════════════════════════════════════════════
    metric_cfgs: list[MetricSpec] = field(default_factory=list)
    playbook_specs: list[PlaybookSpec] = field(default_factory=list)

    def __post_init__(self):
        """后处理：确保 data_path 以 / 结尾"""
        if self.data_path[-1] != "/":
            self.data_path += "/"

    def to_harl_env_args(self) -> dict[str, Any]:
        """
        转换为 HARL 期望的 env_args 结构

        :return: HARL env_args 字典
        """
        # ════════════════════════════════════════════════════════════════
        # 【关键】data_path 需要包含 scenario
        # ════════════════════════════════════════════════════════════════
        # 参考 mapdn_types.py:20 的逻辑：env_dict["data_path"] = f"{env_dict['data_path']}{scenario}"
        # 注意：self.data_path 已经在 __post_init__ 中确保以 / 结尾
        data_path_with_scenario = f"{self.data_path}{self.scenario}"

        # 排除 MMARL 内部字段和不需要的字段
        env_args = {
            "voltage_barrier_type": self.voltage_barrier_type,
            "voltage_weight": self.voltage_weight,
            "q_weight": self.q_weight,
            "line_weight": self.line_weight,
            "dq_dv_weight": self.dq_dv_weight,
            "history": self.history,
            "pv_scale": self.pv_scale,
            "demand_scale": self.demand_scale,
            "state_space": self.state_space,
            "v_upper": self.v_upper,
            "v_lower": self.v_lower,
            "data_path": data_path_with_scenario,  # 使用包含 scenario 的 data_path
            "episode_limit": self.episode_limit,
            "action_scale": self.action_scale,
            "action_bias": self.action_bias,
            "mode": self.mode,
            "reset_action": self.reset_action,
            "seed": self.seed,
            "max_cycles": self.max_cycles,
            "scenario": self.scenario,
            "test_day": self.test_day,
            "test_hour": self.test_hour,
            "test_quarter": self.test_quarter,
        }

        return env_args

    def get_default_metric_specs(self) -> list[MetricSpec]:
        """
        获取默认的 Metric 配置列表

        返回 MAPDN 环境的默认 Metric 配置，包括：

        Episode-level Metrics:
        - EpisodeTerminationMetric: 统计 Episode 终止步数
        - EarlyStopMetric: 统计提前终止的 Episode 数量
        - EpisodeVoltageDeviationMetric: 统计 Episode 平均电压偏差
        - EpisodeRewardMetric: 统计 Episode 累计奖励
        - EpisodeVoltageOutOfControlMetric: 统计 Episode 电压越限百分比
        - EpisodeLowerVoltageViolationMetric: 统计 Episode 低于下限电压的百分比
        - EpisodeUpperVoltageViolationMetric: 统计 Episode 高于上限电压的百分比
        - EpisodeControllableRatioMetric: 统计 Episode 完全可控比率
        - EpisodeAverageVoltageMetric: 统计 Episode 平均电压
        - EpisodeMaxVoltageDropDeviationMetric: 统计 Episode 最大电压跌落偏差
        - EpisodeMaxVoltageRiseDeviationMetric: 统计 Episode 最大电压上升偏差
        - EpisodeLineLossMetric: 统计 Episode 总线损
        - EpisodeQLossMetric: 统计 Episode 无功损耗
        - EpisodeDestroyMetric: 统计 Episode 电网崩溃情况（destroy）

        Step-level Metrics:
        - VoltageDeviationMetric: 统计电压偏差（离额定电压 1.0 pu 的距离）
        - VoltageViolationMetric: 统计电压违规节点数（超出 [v_lower, v_upper] 范围）
        - ReactivePowerMetric: 统计无功功率总和

        :return: MetricSpec 列表
        """
        return [
            # ════════════════════════════════════════════════════════════
            # Episode-level Metrics
            # ════════════════════════════════════════════════════════════
            MetricSpec(
                name="episode_termination",
                impl_id="mapdn.episode_termination",
                params=EpisodeTerminationParams(),
            ),
            MetricSpec(
                name="early_stop",
                impl_id="mapdn.early_stop",
                params=EarlyStopParams(),
            ),
            MetricSpec(
                name="episode_voltage_deviation",
                impl_id="mapdn.episode_voltage_deviation",
                params=EpisodeVoltageDeviationParams(),
            ),
            MetricSpec(
                name="episode_reward",
                impl_id="mapdn.episode_reward",
                params=EpisodeRewardParams(),
            ),
            MetricSpec(
                name="episode_voltage_out_of_control",
                impl_id="mapdn.episode_voltage_out_of_control",
                params=EpisodeVoltageOutOfControlParams(),
            ),
            MetricSpec(
                name="episode_lower_voltage_violation",
                impl_id="mapdn.episode_lower_voltage_violation",
                params=EpisodeLowerVoltageViolationParams(),
            ),
            MetricSpec(
                name="episode_upper_voltage_violation",
                impl_id="mapdn.episode_upper_voltage_violation",
                params=EpisodeUpperVoltageViolationParams(),
            ),
            MetricSpec(
                name="episode_controllable_ratio",
                impl_id="mapdn.episode_controllable_ratio",
                params=EpisodeControllableRatioParams(),
            ),
            MetricSpec(
                name="episode_average_voltage",
                impl_id="mapdn.episode_average_voltage",
                params=EpisodeAverageVoltageParams(),
            ),
            MetricSpec(
                name="episode_max_voltage_drop_deviation",
                impl_id="mapdn.episode_max_voltage_drop_deviation",
                params=EpisodeMaxVoltageDropDeviationParams(),
            ),
            MetricSpec(
                name="episode_max_voltage_rise_deviation",
                impl_id="mapdn.episode_max_voltage_rise_deviation",
                params=EpisodeMaxVoltageRiseDeviationParams(),
            ),
            MetricSpec(
                name="episode_line_loss",
                impl_id="mapdn.episode_line_loss",
                params=EpisodeLineLossParams(),
            ),
            MetricSpec(
                name="episode_q_loss",
                impl_id="mapdn.episode_q_loss",
                params=EpisodeQLossParams(),
            ),
            MetricSpec(
                name="episode_destroy",
                impl_id="mapdn.episode_destroy",
                params=EpisodeDestroyParams(),
            ),
            # ════════════════════════════════════════════════════════════
            # Step-level Metrics
            # ════════════════════════════════════════════════════════════
            MetricSpec(
                name="voltage_deviation",
                impl_id="mapdn.voltage_deviation",
                params=VoltageDeviationParams(),
            ),
            MetricSpec(
                name="voltage_violation",
                impl_id="mapdn.voltage_violation",
                params=VoltageViolationParams(),
            ),
            MetricSpec(
                name="reactive_power",
                impl_id="mapdn.reactive_power",
                params=ReactivePowerParams(),
            ),
        ]
