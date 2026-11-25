"""
SUMO 环境配置类

定义 SumoEnvConfig，继承自 BaseEnvConfig，包含 SUMO 环境的所有参数。
"""

from dataclasses import dataclass, field
from typing import Any, Optional, Union

from mmarl.framework.core.configs.configs import BaseEnvConfig
from mmarl.framework.core.configs.env_id import EnvId
from mmarl.framework.core.env.plugins.core.metrics import MetricSpec
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
from mmarl.framework.envs.sumo.mmarl.metrics import (
    WaitingTimeParams,
    QueueLengthParams,
    AverageSpeedParams,
    SystemTotalWaitingTimeParams,
)


@dataclass
class SumoEnvConfig(BaseEnvConfig):
    """
    SUMO 环境配置

    包含 SUMO 交通信号控制环境的所有参数，以及 metric_cfgs 和 playbook_specs。
    参数说明参考 sources/skill/1.config/global/environment_parameters/defaults/default_sumo.yaml。
    """

    env_id: EnvId = EnvId.SUMO  # type: ignore[assignment]

    # ════════════════════════════════════════════════════════════════
    # 环境基础参数
    # ════════════════════════════════════════════════════════════════
    net_file: str = "packages/SUMO/sumo_rl/nets/RESCO/grid4x4/grid4x4.net.xml"
    route_file: str = "packages/SUMO/sumo_rl/nets/RESCO/grid4x4/grid4x4_1.rou.xml"
    out_csv_name: Optional[str] = None
    use_gui: bool = False
    virtual_display: list[int] = field(default_factory=lambda: [3200, 1800])
    begin_time: int = 0
    num_seconds: int = 3000
    max_depart_delay: int = -1
    waiting_time_memory: int = 1000
    time_to_teleport: int = -1
    delta_time: int = 5
    yellow_time: int = 2
    min_green: int = 5
    max_green: int = 50
    enforce_max_green: bool = False
    single_agent: bool = False
    reward_fn: str = "diff-waiting-time"
    reward_weights: Optional[list[float]] = None
    # NOTE: OmegaConf 不支持 Union[str, type]，使用 Any
    # 实际运行时会被 HARL 接口层硬编码替换为 sumo_rl.DefaultObservationFunction
    observation_class: Any = "DefaultObservationFunction"
    add_system_info: bool = True
    add_per_agent_info: bool = True
    sumo_seed: Union[str, int] = "random"
    fixed_ts: bool = False
    sumo_warnings: bool = False
    additional_sumo_cmd: Optional[str] = None
    render_mode: Optional[str] = None

    # ════════════════════════════════════════════════════════════════
    # MMARL 扩展
    # ════════════════════════════════════════════════════════════════
    metric_cfgs: list[MetricSpec] = field(default_factory=list)
    playbook_specs: list[PlaybookSpec] = field(default_factory=list)

    # ════════════════════════════════════════════════════════════════
    # 计算字段（在 __post_init__ 中设置）
    # ════════════════════════════════════════════════════════════════
    max_cycles: int = field(init=False)

    def __post_init__(self):
        """
        后处理：计算 max_cycles

        SUMO 的 max_cycles 根据 num_seconds 和 delta_time 计算：
        max_cycles = (num_seconds // delta_time) - 1
        """
        # 计算 max_cycles
        self.max_cycles = (self.num_seconds // self.delta_time) - 1

    def to_harl_env_args(self) -> dict[str, Any]:
        """
        转换为 HARL 期望的 env_args 结构

        :return: HARL env_args 字典
        """
        # 排除 MMARL 内部字段和不需要的字段
        env_args = {
            "net_file": self.net_file,
            "route_file": self.route_file,
            "out_csv_name": self.out_csv_name,
            "use_gui": self.use_gui,
            "virtual_display": tuple(self.virtual_display),  # 转换为 tuple
            "begin_time": self.begin_time,
            "num_seconds": self.num_seconds,
            "max_depart_delay": self.max_depart_delay,
            "waiting_time_memory": self.waiting_time_memory,
            "time_to_teleport": self.time_to_teleport,
            "delta_time": self.delta_time,
            "yellow_time": self.yellow_time,
            "min_green": self.min_green,
            "max_green": self.max_green,
            "enforce_max_green": self.enforce_max_green,
            "single_agent": self.single_agent,
            "reward_fn": self.reward_fn,
            "reward_weights": self.reward_weights,
            "observation_class": self.observation_class,
            "add_system_info": self.add_system_info,
            "add_per_agent_info": self.add_per_agent_info,
            "sumo_seed": self.sumo_seed,
            "fixed_ts": self.fixed_ts,
            "sumo_warnings": self.sumo_warnings,
            "additional_sumo_cmd": self.additional_sumo_cmd,
            "render_mode": self.render_mode,
        }

        return env_args

    def get_default_metric_specs(self) -> list[MetricSpec]:
        """
        获取默认的 Metric 配置列表

        返回 SUMO 环境的默认 Metric 配置，包括：

        Step-level Metrics:
        - WaitingTimeMetric: 统计所有车辆的平均等待时间
        - QueueLengthMetric: 统计所有交通信号灯的平均队列长度
        - AverageSpeedMetric: 统计所有车辆的平均速度
        - SystemTotalWaitingTimeMetric: 统计系统总等待时间（所有车辆等待时间之和）

        :return: MetricSpec 列表
        """
        return [
            # ════════════════════════════════════════════════════════════
            # Step-level Metrics
            # ════════════════════════════════════════════════════════════
            MetricSpec(
                name="waiting_time",
                impl_id="sumo.waiting_time",
                params=WaitingTimeParams(),
            ),
            MetricSpec(
                name="queue_length",
                impl_id="sumo.queue_length",
                params=QueueLengthParams(),
            ),
            MetricSpec(
                name="average_speed",
                impl_id="sumo.average_speed",
                params=AverageSpeedParams(),
            ),
            MetricSpec(
                name="system_total_waiting_time",
                impl_id="sumo.system_total_waiting_time",
                params=SystemTotalWaitingTimeParams(),
            ),
        ]
