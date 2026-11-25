from mmarl.framework.core.env import (
    MMARLEnvInterfaceBase,
    GeneralObsType,
    GeneralActionType,
    GeneralShareObservationType,
    ActionAvailableType,
)
from harl.envs.pettingzoo_mw.walker.multiwalker.multiwalker import (
    env_with_raw,
)
from harl.envs.pettingzoo_mw.walker.multiwalker.multiwalker import _env_move
from mmarl.framework.envs.multiwalker.harl.multiwalker_base_env import (
    MultiWalkerEnvBase,
)
from harl.envs.pettingzoo_mw.walker.multiwalker.multiwalker_custom import (
    VIEWPORT_W,
    SCALE,
    FPS,
)
from pettingzoo.utils.conversions import aec_to_parallel_wrapper
import gymnasium as gym
from typing import Any, TYPE_CHECKING
import supersuit as ss
from typing import cast
import numpy as np

if TYPE_CHECKING:
    from mmarl.framework.envs.multiwalker.mmarl.config import MultiWalkerEnvConfig


class MultiWalkerEnvInterface(MMARLEnvInterfaceBase):
    """
    MultiWalker 环境接口：核心环境实现

    只包含核心的环境逻辑，不包含任何 hook mixin。
    如果需要 hook 功能，请使用 MMARLMultiWalkerEnv。
    """

    # 首先，定义必须赋值的变量
    discrete: bool = False  # MultiWalker 使用连续动作空间 (Box)
    max_cycles: int = 500

    library_env: aec_to_parallel_wrapper[str, GeneralObsType, GeneralActionType]
    root_env: MultiWalkerEnvBase  # all_multiwalkers_united (模板方法版本)

    def __init__(self, cfg: "MultiWalkerEnvConfig"):
        """
        初始化 MultiWalker 环境接口

        :param cfg: 环境配置对象
        """
        # 1. 生成环境（通过可 override 的方法）
        self.library_env, self.root_env = self._create_environments(cfg)

        # ════════════════════════════════════════════════════════════════
        # 【关键】从 cfg 同步 max_cycles 到 self.max_cycles
        # ════════════════════════════════════════════════════════════════
        # 类默认值 max_cycles=500，但 cfg 可能设置为其他值（如 1000）
        # 必须同步，否则 step() 中的截断判断会使用错误的默认值
        self.max_cycles = cfg.max_cycles

        # 2. 初始化其他属性
        self._seed = 0

        # 3. 先 reset 一次，确保 library_env.agents 等属性可用
        self.library_env.reset(seed=self._seed)

        # 4. 直接调用 MMARLEnvInterfaceBase.__init__()（跳过 MRO 中的其他类）
        # 这样可以避免在多继承场景下重复调用 MMARLEnvInterfaceWithPluginsBase.__init__()
        MMARLEnvInterfaceBase.__init__(self)

    def _create_environments(
        self, cfg: "MultiWalkerEnvConfig"
    ) -> tuple[
        aec_to_parallel_wrapper[str, GeneralObsType, GeneralActionType],
        MultiWalkerEnvBase,
    ]:
        """
        创建环境实例

        此方法可以被 override 以自定义环境创建逻辑。
        子类可以重写此方法来使用自定义的 library_env 或 root_env。

        :param cfg: 环境配置对象
        :return: (library_env, root_env) 元组
        """
        args = cfg.to_harl_env_args()
        return self._create_environments_with_args(args)

    def _create_environments_with_args(
        self, args: dict[str, Any]
    ) -> tuple[
        aec_to_parallel_wrapper[str, GeneralObsType, GeneralActionType],
        MultiWalkerEnvBase,
    ]:
        """
        从 args 创建环境（供子类复用）

        子类可以重写 _create_environments，然后调用此方法复用封装逻辑。
        例如：可以在调用此方法前修改 args，注入 custom.env_override 等参数。

        :param args: 环境参数字典（已包含 custom.env_override 等）
        :return: (library_env, root_env) 元组
        """
        if "custom" not in args:
            args["custom"] = {}
        if "env_override" not in args["custom"]:
            args["custom"]["env_override"] = MultiWalkerEnvBase

        base_env, raw_env = env_with_raw(**args)
        root_env: MultiWalkerEnvBase = raw_env.env  # type: ignore[assignment]
        library_env = cast(
            aec_to_parallel_wrapper[str, GeneralObsType, GeneralActionType],
            ss.pad_action_space_v0(
                ss.pad_observations_v0(
                    aec_to_parallel_wrapper[str, GeneralObsType, GeneralActionType](
                        base_env
                    )
                )
            ),
        )
        return library_env, root_env

    # ==============================================
    # 【实现核心逻辑】
    # ==============================================

    def step(
        self, actions: list[GeneralActionType]
    ) -> tuple[
        list[GeneralObsType],  # observations
        list[GeneralShareObservationType],  # share_observations
        list[list[float]],  # rewards
        list[bool],  # dones
        list[dict[str, Any]],  # infos
        list[ActionAvailableType] | None,  # action_available
    ]:
        assert self.library_env is not None
        assert self.root_env is not None

        # 1. 获取library_env下的step结果
        (
            dict_observations,
            dict_rewards,
            dict_terminations,
            dict_truncations,
            dict_infos,
        ) = self.library_env.step(self.wrap(list(actions)))
        # 2. obs不需要处理; 处理reward
        total_reward: float = sum([dict_rewards[agent] for agent in self.agents])
        rewards: list[list[float]] = [[total_reward]] * self.n_agents
        # 3. 处理termination
        if self.cur_step == self.max_cycles:
            dict_truncations = {agent: True for agent in self.agents}
            for agent in self.agents:
                dict_infos[agent]["bad_transition"] = True
        dict_dones = {
            agent: dict_terminations[agent] or dict_truncations[agent]
            for agent in self.agents
        }

        # 3. 补充info
        for agent in self.agents:
            assert self.root_env is not None
            assert self.root_env.package is not None
            # 这部分其实本质上也是在metric计算了
            dict_infos[agent]["package_angle"] = (
                self.root_env.package.angle / 3.14 * 180
            )
            dict_infos[agent]["curr_step"] = self.cur_step
            dict_infos[agent]["package_x"] = self.root_env.package.position.x
            if isinstance(self.root_env, _env_move):
                assert self.root_env.target_v is not None
                assert self.root_env.walkers[0].hull is not None
                dict_infos[agent]["v_deviation"] = abs(
                    self.root_env.target_v
                    - 0.3
                    * self.root_env.walkers[0].hull.linearVelocity.x
                    * (VIEWPORT_W / SCALE)
                    / FPS
                )

            # 从 terrain_config 中提取 terrain 参数信息
            if (
                hasattr(self.root_env, "terrain_config")
                and self.root_env.terrain_config
            ):
                # 查找 type='up' 的 segment，提取 angle 和 length
                terrain_angle = None
                terrain_slope_length = None
                for segment in self.root_env.terrain_config:
                    if segment.get("type") == "up":
                        terrain_angle = segment.get("angle", None)
                        terrain_slope_length = segment.get("length", None)
                        break
                dict_infos[agent]["terrain_angle"] = terrain_angle
                dict_infos[agent]["terrain_slope_length"] = terrain_slope_length

        # 更新步数
        self.cur_step += 1

        # 最终，返回结果
        return (
            self.unwrap(dict_observations),
            self.repeat(self.library_env.state()),
            rewards,
            self.unwrap(dict_dones),
            self.unwrap(dict_infos),
            self.get_avail_actions(),
        )

    def reset(
        self,
    ) -> tuple[
        list[GeneralObsType],
        list[GeneralShareObservationType],
        list[ActionAvailableType] | None,
    ]:
        """
        执行 reset（底层实现，会被 MMARLEnvInterfaceWithPluginsBase.reset() 通过 super() 调用）
        """
        self._seed += 1
        self.cur_step = 0
        obs, infos = self.library_env.reset(seed=self._seed)

        # 在 reset 后，将 terrain_config 信息添加到 infos 中
        if hasattr(self.root_env, "terrain_config") and self.root_env.terrain_config:
            terrain_angle = None
            terrain_slope_length = None
            for segment in self.root_env.terrain_config:
                if segment.get("type") == "up":
                    terrain_angle = segment.get("angle", None)
                    terrain_slope_length = segment.get("length", None)
                    break

            # 将 terrain 信息添加到每个 agent 的 infos 中
            # 使用 library_env.agents 确保 agents 列表可用
            agents = (
                self.library_env.agents if hasattr(self.library_env, "agents") else []
            )
            for agent in agents:
                if agent in infos:
                    infos[agent]["terrain_angle"] = terrain_angle
                    infos[agent]["terrain_slope_length"] = terrain_slope_length

        s_obs = self.repeat(self.library_env.state())
        return self.unwrap(obs), s_obs, self.get_avail_actions()

    def close(self) -> None:
        self.library_env.close()

    def render(self) -> np.ndarray[Any, np.dtype[np.uint8]] | None:
        assert self.root_env is not None
        return self.root_env.render()

    def seed(self, seed: int) -> None:
        self._seed = seed
        _ = self.library_env.reset(seed=self._seed)

    # ==============================================
    # 【实现配置方法】
    # ==============================================
    def get_num_agents(self) -> int:
        return self.library_env.num_agents

    def get_agents(self) -> list[str]:
        return self.library_env.agents

    def get_single_observation_space(self, agent: str) -> gym.spaces.Box:
        return self.library_env.observation_space(agent)

    def get_single_action_space(
        self, agent: str
    ) -> gym.spaces.Box | gym.spaces.Discrete:
        return self.library_env.action_space(agent)

    def get_single_share_observation_space(self) -> gym.spaces.Box:
        return self.library_env.state_space
