"""
MultiWalkerDebugSession：MultiWalker 环境的调试会话实现

提供 MW 专用的数据提取方法，复用 MultiWalkerDebugHandler 的逻辑。
"""

from typing import Any

import numpy as np

from mmarl.framework.core.runtime.plugins.optional.debug.session import BaseDebugSession
from mmarl.framework.envs.multiwalker.mmarl.debug.mw_debug_handler import (
    PackageState,
    WalkerState,
)


class MultiWalkerDebugSession(BaseDebugSession):
    """
    MultiWalker 专用调试会话

    提供 MW 专用的数据提取方法：
    - 包裹状态（位置、角度、速度）
    - Walker 状态（位置、角度、是否倒下）
    - 地形信息
    """

    def __init__(self, env: Any, runner: Any, tensorboard_dir: str | None = None):
        """
        初始化 MultiWalkerDebugSession

        :param env: 环境实例
        :param runner: Runner 实例
        :param tensorboard_dir: TensorBoard 日志目录
        """
        super().__init__(env, runner, tensorboard_dir)
        # 用于计算 angular_acceleration 的状态
        self._prev_angular_velocity: float | None = None

    def _get_root_env(self) -> Any:
        """
        获取底层模拟器环境

        :return: root_env
        """
        env = self.env
        # 处理 MMARL 包装（MMARLEnvInterfaceWithPluginsBase）
        if hasattr(env, "root_env"):
            return env.root_env
        return env

    def get_package_state(self) -> PackageState:
        """
        获取包裹的完整状态

        :return: 包裹状态
        """
        root_env = self._get_root_env()
        pkg = root_env.package
        return PackageState(
            x=pkg.position.x,
            y=pkg.position.y,
            angle=pkg.angle,
            velocity_x=pkg.linearVelocity.x,
            velocity_y=pkg.linearVelocity.y,
        )

    def get_package_angle_deg(self) -> float:
        """
        获取包裹角度（度）

        :return: 角度（度）
        """
        root_env = self._get_root_env()
        return abs(root_env.package.angle / 3.14159 * 180)

    def get_package_x(self) -> float:
        """
        获取包裹 x 坐标

        :return: x 坐标
        """
        root_env = self._get_root_env()
        return root_env.package.position.x

    def get_package_y(self) -> float:
        """
        获取包裹 y 坐标

        :return: y 坐标
        """
        root_env = self._get_root_env()
        return root_env.package.position.y

    def get_walker_states(self) -> list[WalkerState]:
        """
        获取所有 Walker 的状态

        :return: Walker 状态列表
        """
        root_env = self._get_root_env()
        states = []
        for i, walker in enumerate(root_env.walkers):
            if walker.hull is None:
                continue
            states.append(
                WalkerState(
                    agent_idx=i,
                    x=walker.hull.position.x,
                    y=walker.hull.position.y,
                    angle=walker.hull.angle,
                    hull_angle=walker.hull.angle,
                    is_fallen=getattr(walker, "is_fallen", False),
                )
            )
        return states

    def get_walker_count(self) -> int:
        """
        获取 Walker 数量

        :return: Walker 数量
        """
        root_env = self._get_root_env()
        return len(root_env.walkers)

    def get_walker_state(self, agent_idx: int) -> WalkerState | None:
        """
        获取指定 Walker 的状态

        :param agent_idx: Walker 索引
        :return: Walker 状态，如果不存在返回 None
        """
        root_env = self._get_root_env()
        if agent_idx >= len(root_env.walkers):
            return None
        walker = root_env.walkers[agent_idx]
        if walker.hull is None:
            return None
        return WalkerState(
            agent_idx=agent_idx,
            x=walker.hull.position.x,
            y=walker.hull.position.y,
            angle=walker.hull.angle,
            hull_angle=walker.hull.angle,
            is_fallen=getattr(walker, "is_fallen", False),
        )

    def get_terrain_height(self, x: float) -> float:
        """
        获取指定 x 位置的地形高度

        使用线性插值查找。

        :param x: x 坐标
        :return: 地形高度
        """
        root_env = self._get_root_env()
        terrain_x = root_env.terrain_x
        terrain_y = root_env.terrain_y

        if len(terrain_x) == 0:
            return 0.0

        # 使用 numpy 的线性插值
        return float(np.interp(x, terrain_x, terrain_y))

    def get_current_slope_angle(self) -> float:
        """
        获取包裹当前位置的斜坡角度（度）

        通过计算局部斜率来估算角度。

        :return: 斜坡角度（度）
        """
        pkg = self.get_package_state()
        x = pkg.x

        # 获取前后两个点的地形高度
        dx = 1.0  # 采样间隔
        y1 = self.get_terrain_height(x - dx)
        y2 = self.get_terrain_height(x + dx)

        # 计算斜率
        slope = (y2 - y1) / (2 * dx)

        # 转换为角度
        angle_rad = np.arctan(slope)
        angle_deg = angle_rad / 3.14159 * 180

        return float(angle_deg)

    def _get_custom_scalars(self) -> dict[str, float]:
        """
        返回 MultiWalker 特定的标量数据

        :return: 标量数据字典
        """
        pkg = self.get_package_state()
        root_env = self._get_root_env()

        # 获取 angular_velocity
        angular_velocity = 0.0
        if hasattr(root_env, "package") and hasattr(root_env.package, "angularVelocity"):
            angular_velocity = float(root_env.package.angularVelocity)

        # 计算 angular_acceleration（角速度的变化率）
        angular_acceleration = 0.0
        if self._prev_angular_velocity is not None:
            angular_acceleration = angular_velocity - self._prev_angular_velocity
        self._prev_angular_velocity = angular_velocity

        scalars = {
            "package/x": pkg.x,
            "package/y": pkg.y,
            "package/angle": pkg.angle,
            "package/velocity_x": pkg.velocity_x,
            "package/velocity_y": pkg.velocity_y,
            "package/angular_velocity": angular_velocity,
            "package/angular_acceleration": angular_acceleration,
            "terrain/slope_angle": self.get_current_slope_angle(),
        }

        # 添加 Walker 状态
        walkers = self.get_walker_states()
        for i, walker in enumerate(walkers[:3]):  # 只记录前 3 个 Walker
            scalars[f"walker_{i}/x"] = walker.x
            scalars[f"walker_{i}/y"] = walker.y
            scalars[f"walker_{i}/angle"] = walker.angle

        # 添加 phase 计算中间值
        if hasattr(root_env, "_phase_debug_info"):
            debug_info = root_env._phase_debug_info
            scalars.update({
                "phase/mean_velocity": debug_info.get("mean_velocity", 0.0),
                "phase/mean_velocity_abs": debug_info.get("mean_velocity_abs", 0.0),
                "phase/jerk_magnitude": debug_info.get("jerk_magnitude", 0.0),
                "phase/var_early": debug_info.get("var_early", 0.0),
                "phase/var_recent": debug_info.get("var_recent", 0.0),
                "phase/oscillation_decaying": float(debug_info.get("oscillation_decaying", False)),
                "phase/jerk_stable": float(debug_info.get("jerk_stable", False)),
                "phase/velocity_low": float(debug_info.get("velocity_low", False)),
                "phase/out_of_bounds": float(debug_info.get("out_of_bounds", False)),
                "phase/high_velocity": float(debug_info.get("high_velocity", False)),
            })

        return scalars

    def _get_render_frame(self) -> np.ndarray | None:
        """
        返回当前渲染帧

        :return: 渲染帧数组 (H, W, C)，如果不支持渲染则返回 None
        """
        try:
            # 尝试渲染
            frame = self.env.render()
            if frame is not None:
                return np.array(frame)
        except Exception:
            # 如果渲染失败，返回 None
            pass
        return None
