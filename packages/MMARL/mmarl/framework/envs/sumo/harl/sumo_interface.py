"""
SUMO 环境接口：核心环境实现

只包含核心的环境逻辑，不包含任何 hook mixin。
如果需要 hook 功能，请使用 MMARLSumoEnv。
"""

from mmarl.framework.core.env import (
    MMARLEnvInterfaceBase,
    GeneralObsType,
    GeneralActionType,
    GeneralShareObservationType,
    ActionAvailableType,
)
from harl.envs.sumo.pettingzoo_sumo_env import PettingZooSumoEnv, SumoEnvConfig
from sumo_rl.environment.env import SumoEnvironment
import gymnasium as gym
from typing import Any, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from mmarl.framework.envs.sumo.mmarl.config import (
        SumoEnvConfig as MMARLSumoEnvConfig,
    )


class SumoEnvInterface(MMARLEnvInterfaceBase):
    """
    SUMO 环境接口：核心环境实现

    只包含核心的环境逻辑，不包含任何 hook mixin。
    如果需要 hook 功能，请使用 MMARLSumoEnv。
    """

    # ════════════════════════════════════════════════════════════════
    # 【必须赋值的变量】
    # ════════════════════════════════════════════════════════════════
    discrete: bool = True  # SUMO 使用离散动作空间 (Discrete)
    max_cycles: int = 599  # 默认值，会被 cfg 覆盖

    library_env: PettingZooSumoEnv
    root_env: SumoEnvironment

    def __init__(self, cfg: "MMARLSumoEnvConfig"):
        """
        初始化 SUMO 环境接口

        :param cfg: 环境配置对象
        """
        # 1. 生成环境（通过可 override 的方法）
        self.library_env, self.root_env = self._create_environments(cfg)

        # ════════════════════════════════════════════════════════════════
        # 【关键】从 cfg 同步 max_cycles 到 self.max_cycles
        # ════════════════════════════════════════════════════════════════
        # 类默认值 max_cycles=599，但 cfg 可能设置为其他值
        # 必须同步，否则 step() 中的截断判断会使用错误的默认值
        self.max_cycles = cfg.max_cycles

        # 2. 初始化其他属性
        self._seed = 0

        # 3. 设置初始 seed（PettingZooSumoEnv 通过 seed() 方法设置）
        self.library_env.seed(self._seed)

        # 4. 先 reset 一次，确保 library_env.agents 等属性可用
        # 注意：PettingZooSumoEnv.reset() 不接受 seed 参数，内部自动管理
        self.library_env.reset()

        # 4. 直接调用 MMARLEnvInterfaceBase.__init__()（跳过 MRO 中的其他类）
        # 这样可以避免在多继承场景下重复调用 MMARLEnvInterfaceWithPluginsBase.__init__()
        MMARLEnvInterfaceBase.__init__(self)

    def _create_environments(
        self, cfg: "MMARLSumoEnvConfig"
    ) -> tuple[PettingZooSumoEnv, SumoEnvironment]:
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
    ) -> tuple[PettingZooSumoEnv, SumoEnvironment]:
        """
        从 args 创建环境（供子类复用）

        子类可以重写 _create_environments，然后调用此方法复用封装逻辑。
        例如：可以在调用此方法前修改 args，注入 custom.env_override 等参数。

        :param args: 环境参数字典
        :return: (library_env, root_env) 元组
        """
        # 导入 PettingZooSumoEnv 和 SumoEnvConfig
        from harl.envs.sumo.pettingzoo_sumo_env import PettingZooSumoEnv

        # 从 args 构造 SumoEnvConfig（排除 MMARL 内部字段）
        config_dict = {k: v for k, v in args.items() if not k.startswith("_mmarl_")}
        # 移除 events 字段（MMARL 使用 playbook_specs）
        if "events" in config_dict:
            del config_dict["events"]

        sumo_cfg = SumoEnvConfig(**config_dict)
        library_env = PettingZooSumoEnv(sumo_cfg)
        root_env: SumoEnvironment = library_env._get_real_env()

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

        # 1. 将 actions 转换为整数列表格式（SUMO 使用离散动作）
        # SUMO 的 step 方法接受 list[int]，而不是 ndarray
        acts: list[int] = [int(action.flatten()[0]) for action in actions]

        # 2. 调用 library_env.step
        # 注意：PettingZooSumoEnv.step 返回的是元组格式
        # (obs, share_obs, rewards, dones, infos, avail_actions)
        obs, share_obs, rewards, dones, infos, avail_actions = self.library_env.step(
            acts
        )

        # 3. 处理截断（max_cycles）
        # 此时 cur_step 已经更新，可以正确判断是否达到 max_cycles
        if self.cur_step == self.max_cycles:
            # 修改 infos，标记为 bad_transition
            # PettingZooSumoEnv 返回的 infos 是列表格式
            for agent_idx in range(len(self.agents)):
                infos[agent_idx]["bad_transition"] = True
            # 修改 dones，标记所有智能体为 done
            dones = [True] * self.n_agents

        # 4. 返回结果（已经是正确格式，无需转换）
        return (
            obs,
            share_obs,
            rewards,
            dones,
            infos,
            avail_actions,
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

        # 设置新的 seed（PettingZooSumoEnv 通过 seed() 方法设置）
        self.library_env.seed(self._seed)

        # 调用 reset（不传 seed 参数，PettingZooSumoEnv.reset() 不接受参数）
        obs, share_obs, avail_actions = self.library_env.reset()

        # 返回结果（已经是正确格式，无需转换）
        return (
            obs,
            share_obs,
            avail_actions,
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
        return self.library_env.observation_space[
            0
        ]  # SUMO 所有智能体共享相同的观测空间

    def get_single_action_space(
        self, agent: str
    ) -> gym.spaces.Box | gym.spaces.Discrete:
        """获取单个智能体的动作空间"""
        return self.library_env.action_space[0]  # SUMO 所有智能体共享相同的动作空间

    def get_single_share_observation_space(self) -> gym.spaces.Box:
        """获取共享观测空间"""
        return self.library_env.share_observation_space[0]
