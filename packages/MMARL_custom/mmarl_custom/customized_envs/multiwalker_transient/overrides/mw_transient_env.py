"""
MultiWalker 暂态环境：扩展观测空间

继承自 multiwalker_custom，在 observation 中增加：
- package_weight：归一化重量
- outage_status：N 维 one-hot（N = n_walkers）
- package_angle_velocity：归一化角速度
- package_angle_acceleration：归一化角加速度
- system_phase_encoded：系统阶段编码（0/1/2）

通过 override 机制替换默认的 MultiWalkerEnv。
"""

from typing import cast
import math

import Box2D
import numpy as np
from gymnasium import spaces

from harl.envs.pettingzoo_mw.walker.multiwalker.multiwalker_custom import (
    CustomB2World,
    BipedalWalker as BipedalWalker_base,
    PACKAGE_LENGTH,
    SCALE,
    TERRAIN_STEP,
    TERRAIN_STARTPAD,
    TERRAIN_HEIGHT,
    TERRAIN_GRASS,
    LEG_H,
    WALKER_SEPERATION,
    FPS,
    FRICTION,
)
from mmarl.framework.envs.multiwalker.harl.multiwalker_base_env import (
    MultiWalkerEnvBase,
)
from Box2D import (
    b2FixtureDef as fixtureDef,
    b2PolygonShape as polygonShape,
    b2EdgeShape as edgeShape,
)


class BipedalWalker(BipedalWalker_base):
    """
    自定义 BipedalWalker：扩展观测空间

    原始观测：31 维（24 + 4 + 3）
    新增维度（追加到末尾）：
    - package_weight_normalized：1 维
    - outage_status：N 维（one-hot）
    - package_angle_velocity_norm：1 维
    - package_angle_acceleration_norm：1 维
    - system_phase_encoded：1 维（0/1/2）

    总维度：35 + N（N = n_walkers）
    """

    def get_observation(self):
        """
        获取 observation，根据 baseline_compatible_obs 决定是否追加新维度

        注意：此方法返回的是 walker 自身的观测（24 维），
        在 scroll_subroutine() 中会添加邻居信息（7 维），
        所以最终观测维度是 24 + 7 + 新增维度 = 31 + 新增维度

        :return: 扩展后的观测向量（24 维或 24 + 新增维度）
        """
        # 原始 24 维（walker 自身状态）
        original_obs = super().get_observation()

        # ════════════════════════════════════════════════════════════════
        # Baseline 兼容模式：如果启用，只返回原始 31 维观测
        # ════════════════════════════════════════════════════════════════
        if self.env.baseline_compatible_obs:
            return original_obs

        # ════════════════════════════════════════════════════════════════
        # 追加新维度到末尾
        # ════════════════════════════════════════════════════════════════
        # package_weight 归一化（假设范围 [0.5, 2.0]）
        weight_norm = self.env.package_weight / 2.0

        # outage_status：one-hot 编码
        outage_one_hot = self.env.outage_status.astype(float)

        # 角速度归一化（rad/s → 归一化）
        # 假设角速度范围 [-2π, 2π] rad/s
        vel_norm = np.clip(self.env.package_angle_velocity / (2 * np.pi), -1.0, 1.0)

        # 角加速度归一化（rad/s² → 归一化）
        # 假设角加速度范围 [-4π, 4π] rad/s²
        acc_norm = np.clip(self.env.package_angle_acceleration / (4 * np.pi), -1.0, 1.0)

        # 系统阶段编码（0=steady, 1=transient, 2=collapse）
        phase = float(self.env.system_phase_code)

        # 拼接新维度
        # original_obs 是列表，需要转换为 numpy array
        original_obs_array = np.array(original_obs)
        new_obs = np.concatenate(
            [
                original_obs_array,
                [weight_norm],
                outage_one_hot,
                [vel_norm, acc_norm, phase],
            ]
        )

        # 维度验证
        # get_observation() 返回的维度：24 (原始) + 1 (weight) + N (outage) + 3 (vel/acc/phase)
        # 在 scroll_subroutine() 中会添加 7 维邻居信息，最终是 31 + 1 + N + 3 = 35 + N
        expected_dim = 24 + 1 + self.env.n_walkers + 3
        assert len(new_obs) == expected_dim, (
            f"Observation dimension mismatch: expected {expected_dim} "
            f"(24 original + 1 weight + {self.env.n_walkers} outage + 3 vel/acc/phase), "
            f"got {len(new_obs)}"
        )

        return new_obs.tolist()  # 转换为列表，保持与父类返回类型一致

    @property
    def observation_space(self):
        """
        Observation space：根据 baseline_compatible_obs 返回正确的维度

        注意：这是最终观测的维度（包含邻居信息）。
        - Baseline 模式：31 维（24 原始 + 7 邻居）
        - Transient 模式：35 + N 维（24 原始 + 7 邻居 + 1 weight + N outage + 3 vel/acc/phase）
        """
        # ════════════════════════════════════════════════════════════════
        # Baseline 兼容模式：返回原始 31 维
        # ════════════════════════════════════════════════════════════════
        if self.env.baseline_compatible_obs:
            dim = 24 + 7  # 24 原始 + 7 邻居
        else:
            # 最终观测维度（包含邻居信息）
            dim = (
                24 + 7 + 1 + self.env.n_walkers + 3
            )  # 24 原始 + 7 邻居 + 1 weight + N outage + 3 vel/acc/phase

        return spaces.Box(
            low=np.float32(-np.inf),
            high=np.float32(np.inf),
            shape=(dim,),
            dtype=np.float32,
        )


class MultiWalkerEnv(MultiWalkerEnvBase):
    """
    自定义 MultiWalkerEnv：扩展状态管理和历史窗口

    新增状态：
    - package_weight：当前包裹重量倍数
    - outage_status：N 维布尔数组
    - package_angle_velocity：角速度（rad/s）
    - package_angle_acceleration：角加速度（rad/s²）
    - system_phase_code：系统阶段编码（0/1/2）
    - angle_history：角度历史窗口
    - velocity_history：角速度历史窗口
    """

    def __init__(self, *args, **kwargs):
        """
        初始化环境，添加新状态变量
        """
        # ════════════════════════════════════════════════════════════════
        # 读取配置参数（从 kwargs 中提取）
        # ════════════════════════════════════════════════════════════════

        # rich.print("kwargs: ", kwargs)
        self.baseline_compatible_obs = kwargs.pop("baseline_compatible_obs", False)
        # 地形起伏参数：控制地形随机起伏的倍数（默认 1.0，保持向后兼容）
        self.terrain_roughness = kwargs.pop("terrain_roughness", 1.0)
        # 暂态地形配置
        self.transient_terrain_enabled = kwargs.pop("transient_terrain_enabled", False)
        self.transient_terrain_angle_min = kwargs.pop(
            "transient_terrain_angle_min", 5.0
        )
        self.transient_terrain_angle_max = kwargs.pop(
            "transient_terrain_angle_max", 20.0
        )
        self.transient_terrain_length_multiplier = kwargs.pop(
            "transient_terrain_length_multiplier", 2.0
        )

        super().__init__(*args, **kwargs)

        # ════════════════════════════════════════════════════════════════
        # 新增状态变量
        # ════════════════════════════════════════════════════════════════
        self.package_weight = 1.0  # 初始重量倍数
        self.outage_status = np.zeros(self.n_walkers, dtype=bool)
        self.outage_reduction = np.zeros(self.n_walkers, dtype=float)  # 降额因子

        # 角动力学
        self.package_angle_velocity = 0.0  # rad/s
        self.prev_package_angle_velocity = 0.0
        self.package_angle_acceleration = 0.0  # rad/s²

        # 系统阶段（由 Metric 更新）
        self.system_phase_code = 0  # 0=steady, 1=transient, 2=collapse

        # 历史窗口（用于 info 传递）
        self.angle_history = []  # 最近 W 步的角度（弧度）
        self.velocity_history = []  # 最近 W 步的角速度（rad/s）
        # 窗口大小需要 >= detector.window_size（默认 15），增加缓冲到 20
        self.max_window_size = 20

    def reset(self):
        """
        重置环境，重置新增状态
        """
        # 重置新增状态（在 super().reset() 之前）
        self.package_weight = 1.0
        self.outage_status.fill(False)
        self.outage_reduction.fill(0.0)
        self.package_angle_velocity = 0.0
        self.prev_package_angle_velocity = 0.0
        self.package_angle_acceleration = 0.0
        self.system_phase_code = 0
        self.angle_history.clear()
        self.velocity_history.clear()

        # 调用父类 reset（会调用 setup() 和 scroll_subroutine()）
        result = super().reset()

        # 确保 previous_pkg_angle 已初始化（super().reset() 后 package 已创建）
        # 父类的 scroll_subroutine() 会更新它，但第一次调用前需要初始化
        if self.package is not None:
            self.previous_pkg_angle = self.package.angle

        return result

    def setup(self):
        """
        设置环境，使用自定义的 BipedalWalker

        完整覆写父类 setup()，避免 walker 被创建两次。
        """
        # ════════════════════════════════════════════════════════════════
        # 公用部分：初始化 Box2D 世界和基础变量
        # ════════════════════════════════════════════════════════════════
        self.viewer = None
        self.world = cast(CustomB2World, Box2D.b2World())  # type: ignore
        self.terrain = None

        # 计算初始位置
        init_x = TERRAIN_STEP * TERRAIN_STARTPAD / 2
        init_y = TERRAIN_HEIGHT + 2 * LEG_H
        self.start_x = [
            init_x + WALKER_SEPERATION * i * TERRAIN_STEP for i in range(self.n_walkers)
        ]

        # ════════════════════════════════════════════════════════════════
        # 私有部分：使用自定义 BipedalWalker
        # ════════════════════════════════════════════════════════════════
        self.walkers = [
            BipedalWalker(
                self, self.world, init_x=sx, init_y=init_y, seed=self.seed_val
            )
            for sx in self.start_x
        ]
        self.observation_space = [agent.observation_space for agent in self.walkers]
        self.action_space = [agent.action_space for agent in self.walkers]

        # state_space 维度更新
        # 注意：state() 方法使用 get_last_obs()，它返回的是 walker.get_observation() 的结果
        # Baseline 模式：get_observation() 返回 24 维，state_space = n_walkers * 24 + 3 (package)
        # Transient 模式：get_observation() 返回 28 + N 维，state_space = n_walkers * (28 + N) + 3 (package)
        if self.baseline_compatible_obs:
            walker_obs_dim = 24  # get_observation() 返回的维度（Baseline 模式）
        else:
            walker_obs_dim = (
                24 + 1 + self.n_walkers + 3
            )  # get_observation() 返回的维度（Transient 模式）

        self.state_space = spaces.Box(
            low=-np.float32(np.inf),
            high=+np.float32(np.inf),
            shape=(
                self.n_walkers * walker_obs_dim + 3,  # 3 维 package
            ),
            dtype=np.float32,
        )

        # ════════════════════════════════════════════════════════════════
        # 公用部分：package 和 shaping 初始化
        # ════════════════════════════════════════════════════════════════
        self.package_scale = self.n_walkers / 1.75
        self.package_length = PACKAGE_LENGTH / SCALE * self.package_scale
        self.prev_shaping = np.zeros(self.n_walkers)
        self.prev_package_shaping = 0.0

    def step(self, action, agent_id, is_last):
        """
        执行 step，应用 outage 降额

        覆写父类方法，在应用动作前对受影响的 walker 进行动作缩放。

        :param action: 动作数组
        :param agent_id: Agent ID
        :param is_last: 是否是最后一个 agent
        """
        # ════════════════════════════════════════════════════════════════
        # 应用 outage 降额（在执行动作前）
        # ════════════════════════════════════════════════════════════════
        action = action.reshape(4)

        if self.outage_status[agent_id]:
            # 缩放该 walker 的动作
            reduction = self.outage_reduction[agent_id]
            action = action * (1 - reduction)

        # ════════════════════════════════════════════════════════════════
        # 调用父类方法（原有逻辑）
        # ════════════════════════════════════════════════════════════════
        # 注意：父类的 step() 会调用 apply_action()，所以我们需要手动调用
        assert self.walkers[agent_id].hull is not None, agent_id
        self.walkers[agent_id].apply_action(action)

        assert self.world is not None
        if is_last:
            self.world.Step(1.0 / FPS, 6 * 30, 2 * 30)
            rewards, done, mod_obs = self.scroll_subroutine()
            self.last_obs = mod_obs
            global_reward = rewards.mean()
            local_reward = rewards * self.local_ratio
            self.last_rewards = (
                global_reward * (1.0 - self.local_ratio)
                + local_reward * self.local_ratio
            )
            self.last_dones = done
            self.frames = self.frames + 1

        if self.render_mode == "human":
            self.render()

    def _update_dynamics(self) -> None:
        """
        Hook：更新角动力学状态

        计算角速度、角加速度，并更新历史窗口。
        """
        assert self.package is not None

        # 从 Box2D 直接读取角速度（rad/s）
        # 注意：这是物理引擎的真实角速度，无需手动差分计算
        self.package_angle_velocity = self.package.angularVelocity

        # 角加速度：对角速度差分
        dt = 1.0 / FPS  # 约 0.02 秒
        self.package_angle_acceleration = (
            self.package_angle_velocity - self.prev_package_angle_velocity
        ) / dt

        # 更新历史窗口（用于 info 传递）
        self.angle_history.append(float(self.package.angle))
        self.velocity_history.append(float(self.package_angle_velocity))

        if len(self.angle_history) > self.max_window_size:
            self.angle_history.pop(0)
            self.velocity_history.pop(0)

        # 更新状态
        self.prev_package_angle_velocity = self.package_angle_velocity

    def _compute_observations(self) -> tuple[np.ndarray, list]:
        """
        Hook：计算观测，扩展观测空间

        在父类观测基础上，添加 weight、outage、vel/acc/phase 等维度。
        """
        # 调用父类方法获取基础观测
        xpos, obs = super()._compute_observations()

        # 注意：BipedalWalker.get_observation() 已经扩展了观测空间
        # 这里只需要返回父类的结果即可（因为 walker.get_observation() 已经包含了扩展维度）

        return xpos, obs

    def _choose_slope_direction(self, current_y: float) -> str:
        """
        选择斜坡方向，优先回归中线

        当高度偏离默认值过多时，自动选择回归方向。
        """
        deviation = current_y - TERRAIN_HEIGHT
        threshold = TERRAIN_HEIGHT * 0.3  # 30% 偏差阈值

        if deviation > threshold:
            return "down"  # 太高，强制下坡
        elif deviation < -threshold:
            return "up"  # 太低，强制上坡
        else:
            return self.np_random.choice(["up", "down"])  # 随机

    def _create_terrain_bodies(self):
        """
        创建 Box2D 地形物体

        从 terrain_x 和 terrain_y 生成 Box2D 静态物体。
        """
        self.terrain_poly = []
        for i in range(len(self.terrain_x) - 1):
            poly = [
                (self.terrain_x[i], self.terrain_y[i]),
                (self.terrain_x[i + 1], self.terrain_y[i + 1]),
            ]
            assert self.world is not None
            t = self.world.CreateStaticBody(
                fixtures=fixtureDef(shape=edgeShape(vertices=poly), friction=FRICTION)
            )
            color = (76, 255 if i % 2 == 0 else 204, 76)
            t.color1 = color
            t.color2 = color
            assert self.terrain is not None
            self.terrain.append(t)
            color = (102, 153, 76)
            poly += [(poly[1][0], 0), (poly[0][0], 0)]
            self.terrain_poly.append((poly, color))
        assert self.terrain is not None
        self.terrain.reverse()

    def _generate_transient_terrain(self):
        """
        生成暂态地形：交替的平地和斜坡

        生成规律的「平地 → 斜坡 → 平地」交替地形，让 walkers 在平地上处于稳态，
        在斜坡上处于暂态，便于训练和评估。

        地形特点：
        - 起始平台（TERRAIN_STARTPAD 步）
        - 交替生成平地段和斜坡段
        - 每段长度 >= min_steps（基于 package_length）
        - 斜坡方向考虑高度边界（回归中线）
        """
        # ════════════════════════════════════════════════════════════════
        # 1. 初始化
        # ════════════════════════════════════════════════════════════════
        self.terrain = []
        self.terrain_x = []
        self.terrain_y = []
        current_step = 0
        y = TERRAIN_HEIGHT
        state = "FLAT"  # 初始状态：平地

        # 计算最小段长度（步数）
        # package_length 在 setup() 中计算，但此时可能还未调用
        # 使用公式：package_length = PACKAGE_LENGTH / SCALE * (n_walkers / 1.75)
        package_length = PACKAGE_LENGTH / SCALE * (self.n_walkers / 1.75)
        min_steps = int(
            self.transient_terrain_length_multiplier * package_length / TERRAIN_STEP
        )

        # ════════════════════════════════════════════════════════════════
        # 2. 起始平台
        # ════════════════════════════════════════════════════════════════
        for i in range(TERRAIN_STARTPAD):
            self.terrain_x.append(i * TERRAIN_STEP)
            self.terrain_y.append(y)
            current_step += 1

        # ════════════════════════════════════════════════════════════════
        # 3. 交替生成平地和斜坡段
        # ════════════════════════════════════════════════════════════════
        while current_step < self.terrain_length:
            # 随机段长度（min_steps 到 2*min_steps）
            segment_length = self.np_random.integers(min_steps, int(min_steps * 1.5))

            if state == "FLAT":
                # 生成平地段
                for _ in range(segment_length):
                    if current_step >= self.terrain_length:
                        break
                    self.terrain_x.append(current_step * TERRAIN_STEP)
                    self.terrain_y.append(y)
                    current_step += 1
                state = "SLOPE"
            else:  # SLOPE
                # 选择斜坡方向（考虑高度边界）
                direction = self._choose_slope_direction(y)
                # 随机选择坡度
                angle = self.np_random.uniform(
                    self.transient_terrain_angle_min, self.transient_terrain_angle_max
                )
                # 计算每步高度变化
                height_per_step = TERRAIN_STEP * math.tan(math.radians(angle))
                if direction == "down":
                    height_per_step = -height_per_step

                # 生成斜坡段
                for _ in range(segment_length):
                    if current_step >= self.terrain_length:
                        break
                    y += height_per_step
                    self.terrain_x.append(current_step * TERRAIN_STEP)
                    self.terrain_y.append(y)
                    current_step += 1
                state = "FLAT"

        # ════════════════════════════════════════════════════════════════
        # 4. 创建 Box2D 地形物体
        # ════════════════════════════════════════════════════════════════
        self._create_terrain_bodies()

    def _generate_terrain(self, hardcore):
        """
        覆写地形生成，支持 terrain_roughness 参数和暂态地形模式

        基于父类逻辑，但将地形起伏乘以 terrain_roughness 倍数。
        当 terrain_roughness=1.0 时，行为与父类完全一致（向后兼容）。
        """
        assert self.world is not None
        # 暂态地形模式优先
        if self.transient_terrain_enabled:
            self._generate_transient_terrain()
            return
        # 如果提供了自定义地形配置，使用配置生成地形
        if self.terrain_config is not None:
            self._generate_custom_terrain()
            print("Custom terrain generated")
            return

        # 使用原有的随机生成方式，但支持 terrain_roughness 倍数
        GRASS, STUMP, STAIRS, PIT, _STATES_ = range(5)
        state = GRASS
        velocity = 0.0
        y = TERRAIN_HEIGHT
        counter = TERRAIN_STARTPAD
        oneshot = False
        self.terrain = []
        self.terrain_x = []
        self.terrain_y = []
        original_y = 0
        for i in range(self.terrain_length):
            x = i * TERRAIN_STEP
            self.terrain_x.append(x)

            if state == GRASS and not oneshot:
                velocity = 0.8 * velocity + 0.01 * np.sign(TERRAIN_HEIGHT - y)
                if i > TERRAIN_STARTPAD:
                    # 【关键修改】将地形起伏乘以 terrain_roughness
                    velocity += (
                        self.np_random.uniform(-1, 1) / SCALE * self.terrain_roughness
                    )
                y += velocity

            elif state == PIT and oneshot:
                counter = self.np_random.integers(3, 5)
                poly = [
                    (x, y),
                    (x + TERRAIN_STEP, y),
                    (x + TERRAIN_STEP, y - 4 * TERRAIN_STEP),
                    (x, y - 4 * TERRAIN_STEP),
                ]
                t = self.world.CreateStaticBody(
                    fixtures=fixtureDef(
                        shape=polygonShape(vertices=poly), friction=FRICTION
                    )
                )
                t.color1, t.color2 = (255, 255, 255), (153, 153, 153)
                self.terrain.append(t)
                t = self.world.CreateStaticBody(
                    fixtures=fixtureDef(
                        shape=polygonShape(
                            vertices=[
                                (p[0] + TERRAIN_STEP * counter, p[1]) for p in poly
                            ]
                        ),
                        friction=FRICTION,
                    )
                )
                t.color1, t.color2 = (255, 255, 255), (153, 153, 153)
                self.terrain.append(t)
                counter += 2
                original_y = y

            elif state == PIT and not oneshot:
                y = original_y
                if counter > 1:
                    y -= 4 * TERRAIN_STEP

            elif state == STUMP and oneshot:
                counter = self.np_random.integers(1, 3)
                poly = [
                    (x, y),
                    (x + counter * TERRAIN_STEP, y),
                    (x + counter * TERRAIN_STEP, y + counter * TERRAIN_STEP),
                    (x, y + counter * TERRAIN_STEP),
                ]
                t = self.world.CreateStaticBody(
                    fixtures=fixtureDef(
                        shape=polygonShape(vertices=poly), friction=FRICTION
                    )
                )
                t.color1, t.color2 = (255, 255, 255), (153, 153, 153)
                self.terrain.append(t)

            elif state == STAIRS and oneshot:
                stair_height = +1 if self.np_random.random() > 0.5 else -1
                stair_width = self.np_random.integers(4, 5)
                stair_steps = self.np_random.integers(3, 5)
                original_y = y
                for s in range(stair_steps):
                    poly = [
                        (
                            x + (s * stair_width) * TERRAIN_STEP,
                            y + (s * stair_height) * TERRAIN_STEP,
                        ),
                        (
                            x + ((1 + s) * stair_width) * TERRAIN_STEP,
                            y + (s * stair_height) * TERRAIN_STEP,
                        ),
                        (
                            x + ((1 + s) * stair_width) * TERRAIN_STEP,
                            y + (-1 + s * stair_height) * TERRAIN_STEP,
                        ),
                        (
                            x + (s * stair_width) * TERRAIN_STEP,
                            y + (-1 + s * stair_height) * TERRAIN_STEP,
                        ),
                    ]
                    t = self.world.CreateStaticBody(
                        fixtures=fixtureDef(
                            shape=polygonShape(vertices=poly), friction=FRICTION
                        )
                    )
                    t.color1, t.color2 = (255, 255, 255), (153, 153, 153)
                    self.terrain.append(t)
                counter = stair_steps * stair_width

            elif state == STAIRS and not oneshot:
                stair_height = +1 if self.np_random.random() > 0.5 else -1
                stair_width = self.np_random.integers(4, 5)
                stair_steps = self.np_random.integers(3, 5)
                s = stair_steps * stair_width - counter - stair_height
                n = s / stair_width
                y = original_y + (n * stair_height) * TERRAIN_STEP

            oneshot = False
            self.terrain_y.append(y)
            counter -= 1
            if counter == 0:
                counter = self.np_random.integers(TERRAIN_GRASS // 2, TERRAIN_GRASS)
                if state == GRASS and hardcore:
                    state = self.np_random.integers(1, _STATES_)
                    oneshot = True
                else:
                    state = GRASS
                    oneshot = True

        self.terrain_poly = []
        for i in range(self.terrain_length - 1):
            poly = [
                (self.terrain_x[i], self.terrain_y[i]),
                (self.terrain_x[i + 1], self.terrain_y[i + 1]),
            ]
            t = self.world.CreateStaticBody(
                fixtures=fixtureDef(shape=edgeShape(vertices=poly), friction=FRICTION)
            )
            color = (76, 255 if i % 2 == 0 else 204, 76)
            t.color1 = color
            t.color2 = color
            self.terrain.append(t)
            color = (102, 153, 76)
            poly += [(poly[1][0], 0), (poly[0][0], 0)]
            self.terrain_poly.append((poly, color))
        self.terrain.reverse()
