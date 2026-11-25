from abc import ABC, abstractmethod
import gymnasium as gym
from typing import TypeVar, Any, final, cast, Protocol
import numpy as np
from dataclasses import dataclass

T = TypeVar("T")
TypeAgentId = str  # agents里键的类型，写死成str，省一点脑细胞，比如"agent_0"

NT = TypeVar("NT", bound=np.generic)
GeneralArrayType = np.ndarray[tuple[int], np.dtype[NT]]
GeneralObsType = GeneralArrayType[np.float32 | np.int32]
GeneralShareObservationType = GeneralArrayType[np.float32 | np.int32]
GeneralActionType = GeneralArrayType[np.float32 | np.int32]

ActionAvailableType = list[int]


# ==============================================
# Step/Reset 返回类型别名（简化类型注解）
# ==============================================
StepReturnType = tuple[
    list[GeneralObsType],
    list[GeneralShareObservationType],
    list[list[float]],
    list[bool],
    list[dict[str, Any]],
    list[ActionAvailableType] | None,
]

ResetReturnType = tuple[
    list[GeneralObsType],
    list[GeneralShareObservationType],
    list[ActionAvailableType] | None,
]


class MMARLEnvInterfaceProtocol(Protocol):
    """
    MMARLEnvInterfaceBase 的 Protocol 定义：静态类型检查用

    用于在不导入 MMARLEnvInterfaceBase 的情况下进行类型标注。
    """

    cur_step: int

    def step(self, actions: list[GeneralActionType]) -> StepReturnType: ...

    def reset(self) -> ResetReturnType: ...


class MMARLEnvInterfaceBase(ABC):
    """
    MMARLEnvInterfaceBase 是所有在MMARL标准下定义与HARL接口类的基类。
    变量区分规则：
    1. 【必须赋值】：仅声明类型注解（无默认值），子类必须在__init__前赋值
    2. 【默认值】：直接赋值默认值，子类可覆盖
    """

    # ==============================================
    # 【必须赋值】
    # ==============================================
    discrete: bool  # 是否离散动作空间
    max_cycles: int  # 最大周期数

    # ==============================================
    # 【运行中使用的变量】
    # ==============================================
    cur_step: int = 0  # 当前步数
    is_eval: bool = False  # 是否为评估模式
    env_rank: int = 0  # 环境在 VecEnv 中的 rank（用于参数扫描等场景）

    # ==============================================
    # 【环境】
    # ==============================================
    library_env: Any | None  # RL库兼容层环境（如 pettingzoo wrapper）
    root_env: Any | None  # 能直接操作模拟器的env（包含各种模拟信息）

    # ==============================================
    # 初始化
    # ==============================================
    def __init__(self):
        assert self.library_env is not None, (
            "应当先实例化library_env，再调用super().__init()"
        )
        assert self.root_env is not None, "应当先实例化root_env，再调用super().__init()"

        self.n_agents: int = self.get_num_agents()
        self.agents: list[TypeAgentId] = self.get_agents()
        self.share_observation_space: list[gym.spaces.Box] = (
            self.get_env_share_observation_space()
        )
        self.observation_space: list[gym.spaces.Box] = self.get_env_observation_space()
        self.action_space: list[gym.spaces.Box | gym.spaces.Discrete] = (
            self.get_env_action_space()
        )

    # ==============================================
    # 【必须实现】：关键RL步骤
    # ==============================================
    @abstractmethod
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

        :param actions: 智能体动作列表，类型为 GeneralActionType
        :return: 包含以下元素的元组：
            - observations: 智能体观测列表，每个观测类型为 GeneralObsType
            - share_observations: 智能体共享观测列表，每个共享观测类型为 GeneralShareObservationType
            - rewards: 智能体奖励列表，每个智能体的奖励为一个浮点数列表
            - terminateds: 智能体终止标志列表，每个标志为布尔值
            - infos: 智能体信息列表，每个信息为字典类型
            - action_available: 智能体可用动作列表，类型为 ActionAvailableType 的列表或 None
        """
        self.cur_step += 1
        pass

    @dataclass
    class StepData:
        observations: list[GeneralObsType]
        share_observations: list[GeneralShareObservationType]
        rewards: list[list[float]]
        dones: list[bool]
        infos: list[dict[str, Any]]
        action_available: list[ActionAvailableType] | None

    def named_step(self, actions: list[GeneralActionType]) -> StepData:
        obs, share_obs, rew, dones, info, action_available = self.step(actions)
        return self.StepData(
            observations=obs,
            share_observations=share_obs,
            rewards=rew,
            dones=dones,
            infos=info,
            action_available=action_available,
        )

    @abstractmethod
    def reset(
        self,
    ) -> tuple[
        list[GeneralObsType],
        list[GeneralShareObservationType],
        list[ActionAvailableType] | None,
    ]:
        """
        重置环境

        :return: 包含以下元素的元组：
            - observations: 智能体观测列表，每个观测类型为 GeneralObsType
            - share_observations: 智能体共享观测列表，每个共享观测类型为 GeneralShareObservationType
            - action_available: 智能体可用动作列表，类型为 ActionAvailableType 的列表或 None
        """
        pass

    @abstractmethod
    def close(self) -> None:
        """关闭环境"""
        pass

    @abstractmethod
    def render(self) -> np.ndarray[Any, np.dtype[np.uint8]] | None:
        """渲染环境"""
        pass

    @abstractmethod
    def seed(self, seed: int) -> None:
        """设置随机种子"""
        pass

    # ==============================================
    # 【必须实现】：和Env的交换信息
    # ==============================================
    @abstractmethod
    def get_num_agents(self) -> int:
        pass

    @abstractmethod
    def get_agents(self) -> list[str]:
        pass

    @abstractmethod
    def get_single_observation_space(self, agent: TypeAgentId) -> gym.spaces.Box:
        pass

    @abstractmethod
    def get_single_action_space(
        self, agent: TypeAgentId
    ) -> gym.spaces.Box | gym.spaces.Discrete:
        pass

    @abstractmethod
    def get_single_share_observation_space(self) -> gym.spaces.Box:
        pass

    # ==============================================
    # 【默认的space计算实现】 不许覆写
    # ==============================================
    @final
    def get_env_share_observation_space(self) -> list[gym.spaces.Box]:
        return self.repeat(self.get_single_share_observation_space())

    @final
    def get_env_observation_space(self) -> list[gym.spaces.Box]:
        return [self.get_single_observation_space(agent) for agent in self.agents]

    @final
    def get_env_action_space(self) -> list[gym.spaces.Box | gym.spaces.Discrete]:
        return [self.get_single_action_space(agent) for agent in self.agents]

    # ==============================================
    # 【HARL风味utils实现】
    # ==============================================
    def get_avail_actions(self) -> list[ActionAvailableType] | None:
        """获取所有智能体的可用动作"""
        if self.discrete:
            avail_actions = []
            for agent_id in range(self.n_agents):
                avail_agent = self.get_avail_agent_actions(agent_id)
                avail_actions.append(avail_agent)
            return avail_actions
        else:
            return None

    def get_avail_agent_actions(self, agent_idx: int) -> ActionAvailableType:
        """获取单个智能体的可用动作"""
        if isinstance(self.action_space[agent_idx], gym.spaces.Discrete):
            space = cast(gym.spaces.Discrete, self.action_space[agent_idx])
            action_a = space.n
            return [1] * action_a
        else:
            space = cast(gym.spaces.Box, self.action_space[agent_idx])
            assert space.shape is not None
            return [1] * space.shape[0]

    @final
    def wrap(self, lam: list[T]) -> dict[TypeAgentId, T]:
        """
        将数组转换为字典，key为agent_id，value为数组中的元素

        :param lam: 要转换的数组
        :return: 转换后的字典
        """
        d: dict[TypeAgentId, T] = {}
        for i, agent in enumerate[TypeAgentId](iterable=self.agents):
            d[agent] = lam[i]
        return d

    @final
    def unwrap(self, d: dict[TypeAgentId, T]) -> list[T]:
        """
        将字典转换为数组，数组中的元素为字典中的value

        :param d: 要转换的字典
        :return: 转换后的数组
        """
        _tmp: list[T] = []
        for agent in self.agents:
            _tmp.append(d[agent])
        return _tmp

    @final
    def repeat(self, a: T) -> list[T]:
        """
        将元素重复n_agents次

        :param a: 要重复的元素
        :return: 重复后的数组
        """
        return [a for _ in range(self.n_agents)]
