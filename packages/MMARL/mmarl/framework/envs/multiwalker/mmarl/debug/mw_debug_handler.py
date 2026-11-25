"""
MultiWalkerDebugHandler：MultiWalker 环境的调试处理器基类

提供 MW 专用的数据提取方法：
- 包裹状态（位置、角度、速度）
- Walker 状态（位置、角度、是否倒下）
- 地形信息
- 观测分解（各部分的含义）
"""

from dataclasses import dataclass

import numpy as np

from mmarl.framework.core.runtime.plugins.optional.debug import BaseDebugHandler, DebugStepContext


@dataclass
class PackageState:
    """包裹状态"""

    x: float
    y: float
    angle: float
    velocity_x: float
    velocity_y: float


@dataclass
class WalkerState:
    """Walker 状态"""

    agent_idx: int
    x: float
    y: float
    angle: float
    hull_angle: float
    is_fallen: bool


class MultiWalkerDebugHandler(BaseDebugHandler):
    """
    MultiWalker 环境的调试处理器基类
    
    提供 MW 专用的数据提取方法：
    - 包裹状态（位置、角度、速度）
    - Walker 状态（位置、角度、是否倒下）
    - 地形信息
    - 观测分解（各部分的含义）
    
    使用方式：
    ```python
    class MyMWDebugHandler(MultiWalkerDebugHandler):
        def on_step(self, ctx: DebugStepContext) -> None:
            package = self.get_package_state(ctx)
            walkers = self.get_walker_states(ctx)
            # ... 自定义逻辑
    ```
    """

    # ════════════════════════════════════════════════════════════════
    # 包裹状态
    # ════════════════════════════════════════════════════════════════

    def get_package_state(self, ctx: DebugStepContext) -> PackageState:
        """
        获取包裹的完整状态
        
        :param ctx: 步骤上下文
        :return: 包裹状态
        """
        root_env = self.get_root_env(ctx)
        pkg = root_env.package
        return PackageState(
            x=pkg.position.x,
            y=pkg.position.y,
            angle=pkg.angle,
            velocity_x=pkg.linearVelocity.x,
            velocity_y=pkg.linearVelocity.y,
        )

    def get_package_angle_deg(self, ctx: DebugStepContext) -> float:
        """
        获取包裹角度（度）
        
        :param ctx: 步骤上下文
        :return: 角度（度）
        """
        root_env = self.get_root_env(ctx)
        return abs(root_env.package.angle / 3.14159 * 180)

    def get_package_x(self, ctx: DebugStepContext) -> float:
        """
        获取包裹 x 坐标
        
        :param ctx: 步骤上下文
        :return: x 坐标
        """
        root_env = self.get_root_env(ctx)
        return root_env.package.position.x

    def get_package_y(self, ctx: DebugStepContext) -> float:
        """
        获取包裹 y 坐标
        
        :param ctx: 步骤上下文
        :return: y 坐标
        """
        root_env = self.get_root_env(ctx)
        return root_env.package.position.y

    # ════════════════════════════════════════════════════════════════
    # Walker 状态
    # ════════════════════════════════════════════════════════════════

    def get_walker_states(self, ctx: DebugStepContext) -> list[WalkerState]:
        """
        获取所有 Walker 的状态
        
        :param ctx: 步骤上下文
        :return: Walker 状态列表
        """
        root_env = self.get_root_env(ctx)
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

    def get_walker_count(self, ctx: DebugStepContext) -> int:
        """
        获取 Walker 数量
        
        :param ctx: 步骤上下文
        :return: Walker 数量
        """
        root_env = self.get_root_env(ctx)
        return len(root_env.walkers)

    def get_walker_state(
        self, ctx: DebugStepContext, agent_idx: int
    ) -> WalkerState | None:
        """
        获取指定 Walker 的状态
        
        :param ctx: 步骤上下文
        :param agent_idx: Walker 索引
        :return: Walker 状态，如果不存在返回 None
        """
        root_env = self.get_root_env(ctx)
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

    # ════════════════════════════════════════════════════════════════
    # 地形信息
    # ════════════════════════════════════════════════════════════════

    def get_terrain_height(self, ctx: DebugStepContext, x: float) -> float:
        """
        获取指定 x 位置的地形高度
        
        使用线性插值查找。
        
        :param ctx: 步骤上下文
        :param x: x 坐标
        :return: 地形高度
        """
        root_env = self.get_root_env(ctx)
        terrain_x = root_env.terrain_x
        terrain_y = root_env.terrain_y

        if len(terrain_x) == 0:
            return 0.0

        # 使用 numpy 的线性插值
        return float(np.interp(x, terrain_x, terrain_y))

    def get_current_slope_angle(self, ctx: DebugStepContext) -> float:
        """
        获取包裹当前位置的斜坡角度（度）
        
        通过计算局部斜率来估算角度。
        
        :param ctx: 步骤上下文
        :return: 斜坡角度（度）
        """
        pkg = self.get_package_state(ctx)
        x = pkg.x

        # 获取前后两个点的地形高度
        dx = 1.0  # 采样间隔
        y1 = self.get_terrain_height(ctx, x - dx)
        y2 = self.get_terrain_height(ctx, x + dx)

        # 计算斜率
        slope = (y2 - y1) / (2 * dx)

        # 转换为角度
        angle_rad = np.arctan(slope)
        angle_deg = angle_rad / 3.14159 * 180

        return float(angle_deg)

    # ════════════════════════════════════════════════════════════════
    # 观测分解（根据观测结构解析各部分）
    # ════════════════════════════════════════════════════════════════
    #
    # MultiWalker 观测结构（标准版本，22 维）：
    # - [0:4]: hull 相关（位置、角度等）
    # - [4:14]: leg 相关（10 维）
    # - [14:22]: lidar 相关（8 维）
    #
    # 注意：不同版本的 MultiWalker 观测维度可能不同，子类可覆写这些方法

    def get_hull_obs(
        self, ctx: DebugStepContext, agent_idx: int = 0
    ) -> np.ndarray:
        """
        获取 hull 相关的观测（位置、角度等）
        
        :param ctx: 步骤上下文
        :param agent_idx: Agent 索引（默认 0）
        :return: hull 观测（4 维）
        """
        return self.get_obs_slice(ctx, 0, 4, agent_idx)

    def get_leg_obs(self, ctx: DebugStepContext, agent_idx: int = 0) -> np.ndarray:
        """
        获取腿部相关的观测
        
        :param ctx: 步骤上下文
        :param agent_idx: Agent 索引（默认 0）
        :return: leg 观测（10 维）
        """
        return self.get_obs_slice(ctx, 4, 14, agent_idx)

    def get_lidar_obs(
        self, ctx: DebugStepContext, agent_idx: int = 0
    ) -> np.ndarray:
        """
        获取 lidar 相关的观测
        
        :param ctx: 步骤上下文
        :param agent_idx: Agent 索引（默认 0）
        :return: lidar 观测（8 维）
        """
        return self.get_obs_slice(ctx, 14, 22, agent_idx)
