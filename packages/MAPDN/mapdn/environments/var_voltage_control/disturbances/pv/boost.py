# from mapdn.environments.var_voltage_control.disturbances import DisturbanceBase
# from mapdn.environments.var_voltage_control.voltage_control_env import VoltageControl

import numpy as np


class PVBoost:
    """
    对 PV 出力做扰动的类（模拟辐照度剧烈跳变：云破 / 云遮）。

    multiplier > 1.0 → 云破：PV 出力骤增 → 倒灌增强 → 上越界
    multiplier < 1.0 → 云遮：PV 出力骤降 → 失去无功支撑 → 下越界
    multiplier = 0.0 → PV 完全脱离（与 pv_stop 不同：pv_stop 只 disable agent action）

    disturbance_args: dict = {"multiplier": 1.5}
    """

    def __init__(self, env, disturbance_args: dict):
        # super().__init__(env, disturbance_args)
        self.type = "pv_boost"
        self.env = env
        self.disturbance_args = disturbance_args

    def start(self):
        self.env = self.env  # 激活 python 类型推断（与 LoadChange 同款写法）

        # 应用倍率
        self.env.powergrid.sgen["p_mw"] = (
            self.env.powergrid.sgen["p_mw"] * self.disturbance_args["multiplier"]
        )

        # clip 到 s_max（容量圆约束）：
        # 否则 _clip_reactive_power 中 sqrt(s_max² − p²) 会 NaN
        # 物理意义：云破让辐照超额时，PV 逆变器只能输出到额定容量
        for i, smax in enumerate(self.env.s_max):
            if self.env.powergrid.sgen["p_mw"][i] > smax:
                self.env.powergrid.sgen["p_mw"][i] = smax

    def end(self):
        pass
