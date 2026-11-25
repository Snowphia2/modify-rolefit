"""
MAPDN 环境接口：核心环境实现

只包含核心的环境逻辑，不包含任何 hook mixin。
如果需要 hook 功能，请使用 MMARLMapdnEnv。
"""

from mmarl.framework.core.env import (
    MMARLEnvInterfaceBase,
    GeneralObsType,
    GeneralActionType,
    GeneralShareObservationType,
    ActionAvailableType,
)
from harl.envs.mapdn.mapdn_env import MapdnWrapperEnv
from mapdn.environments.var_voltage_control.voltage_control_env import VoltageControl
import gymnasium as gym
from typing import Any, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from mmarl.framework.envs.mapdn.mmarl.config import MapdnEnvConfig


class MapdnEnvInterface(MMARLEnvInterfaceBase):
    """
    MAPDN 环境接口：核心环境实现

    只包含核心的环境逻辑，不包含任何 hook mixin。
    如果需要 hook 功能，请使用 MMARLMapdnEnv。
    """

    # ════════════════════════════════════════════════════════════════
    # 【必须赋值的变量】
    # ════════════════════════════════════════════════════════════════
    discrete: bool = False  # MAPDN 使用连续动作空间 (Box)
    max_cycles: int = 240

    library_env: MapdnWrapperEnv
    root_env: VoltageControl

    def __init__(self, cfg: "MapdnEnvConfig"):
        """
        初始化 MAPDN 环境接口

        :param cfg: 环境配置对象
        """
        # 1. 生成环境（通过可 override 的方法）
        self.library_env, self.root_env = self._create_environments(cfg)

        # ════════════════════════════════════════════════════════════════
        # 【关键】从 cfg 同步 max_cycles 到 self.max_cycles
        # ════════════════════════════════════════════════════════════════
        # 类默认值 max_cycles=240，但 cfg 可能设置为其他值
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
        self, cfg: "MapdnEnvConfig"
    ) -> tuple[MapdnWrapperEnv, VoltageControl]:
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
    ) -> tuple[MapdnWrapperEnv, VoltageControl]:
        """
        从 args 创建环境（供子类复用）

        子类可以重写 _create_environments，然后调用此方法复用封装逻辑。
        例如：可以在调用此方法前修改 args，注入 custom.env_override 等参数。

        :param args: 环境参数字典
        :return: (library_env, root_env) 元组
        """
        # 导入 MapdnWrapperEnv 和 MapdnEnvConfig
        from harl.envs.mapdn.mapdn_env import MapdnWrapperEnv, MapdnEnvConfig

        # 从 args 构造 MapdnEnvConfig（排除 MMARL 内部字段）
        config_dict = {k: v for k, v in args.items() if not k.startswith("_mmarl_")}
        # 移除 events 字段（MMARL 使用 playbook_specs）
        if "events" in config_dict:
            del config_dict["events"]

        mapdn_cfg = MapdnEnvConfig(**config_dict)
        library_env = MapdnWrapperEnv(mapdn_cfg, disturbances=[])
        root_env: VoltageControl = library_env.real_env

        return library_env, root_env

    # ════════════════════════════════════════════════════════════════
    # 【实现核心逻辑】
    # ════════════════════════════════════════════════════════════════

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
        """
        环境步进函数

        :param actions: 智能体动作列表
        :return: (observations, share_observations, rewards, dones, infos, action_available)
        """
        assert self.library_env is not None
        assert self.root_env is not None

        # ════════════════════════════════════════════════════════════════
        # 【关键】先更新 cur_step，再判断截断
        # ════════════════════════════════════════════════════════════════
        # 与原始实现保持一致：在 step() 开始时更新 cur_step
        self.cur_step += 1

        # 1. 将 actions 转换为列表格式（MAPDN 期望的是列表）
        # MAPDN 的 step 方法接受 list[float]，而不是 ndarray
        acts: list[float] = [float(action.flatten()[0]) for action in actions]

        # 2. 调用 library_env.step
        # 注意：MapdnWrapperEnv.step 返回的是字典格式
        dict_obs, dict_rewards, dict_terminations, dict_truncations, dict_infos = (
            self.library_env.step(acts)  # type: ignore[arg-type]
        )

        # 3. 处理截断（max_cycles）
        # 此时 cur_step 已经更新，可以正确判断是否达到 max_cycles
        if self.cur_step == self.max_cycles:
            dict_truncations = {agent: True for agent in self.agents}
            for agent in self.agents:
                dict_infos[agent]["bad_transition"] = True

        # 4. 合并 termination 和 truncation
        dict_dones = {
            agent: dict_terminations[agent] or dict_truncations[agent]
            for agent in self.agents
        }

        # 5. 补充 info（添加当前步数）
        for agent in self.agents:
            dict_infos[agent]["curr_step"] = self.cur_step

        # 6. 处理 reward（MAPDN 返回的是单个 reward，需要转换为共享 reward）
        total_reward: float = sum([dict_rewards[agent] for agent in self.agents])
        rewards: list[list[float]] = [[total_reward]] * self.n_agents

        # 7. 获取全局状态（share_observations）
        global_state = self.library_env.state()

        # 8. 返回结果
        return (
            self.unwrap(dict_obs),
            self.repeat(global_state),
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
        obs, global_state = self.library_env.reset(seed=self._seed)

        # 返回结果
        return (
            self.unwrap(obs),
            self.repeat(global_state),
            self.get_avail_actions(),
        )

    def close(self) -> None:
        """关闭环境"""
        self.library_env.close()

    def render(self) -> np.ndarray[Any, np.dtype[np.uint8]] | None:
        """渲染环境"""
        self.library_env.render()
        return None

    def seed(self, seed: int) -> None:
        """设置随机种子"""
        self._seed = seed
        from harl.utils.envs_tools import set_seed

        set_seed({"seed_specify": True, "seed": seed})

    # ════════════════════════════════════════════════════════════════
    # 【实现配置方法】
    # ════════════════════════════════════════════════════════════════

    def get_num_agents(self) -> int:
        """获取智能体数量"""
        return self.library_env.n_agents

    def get_agents(self) -> list[str]:
        """获取智能体列表"""
        return self.library_env.agents

    def get_single_observation_space(self, agent: str) -> gym.spaces.Box:
        """获取单个智能体的观测空间"""
        return self.library_env.observation_space()

    def get_single_action_space(
        self, agent: str
    ) -> gym.spaces.Box | gym.spaces.Discrete:
        """获取单个智能体的动作空间"""
        return self.library_env.action_space()

    def get_single_share_observation_space(self) -> gym.spaces.Box:
        """获取共享观测空间"""
        return self.library_env.global_state_space()
