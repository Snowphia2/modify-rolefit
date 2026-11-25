"""
Overcooked 环境接口：核心环境实现

只包含核心的环境逻辑，不包含任何 hook mixin。
如果需要 hook 功能，请使用 MMARLOvercookedEnv。
"""

from mmarl.framework.core.env import (
    MMARLEnvInterfaceBase,
    GeneralObsType,
    GeneralActionType,
    GeneralShareObservationType,
    ActionAvailableType,
)
from harl.envs.overcooked.pettingzoo_overcooked_env import (
    PettingZooOvercookedEnv,
)
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
import gymnasium as gym
from typing import Any, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from mmarl.framework.envs.overcooked.mmarl.config import (
        OvercookedEnvConfig as MMARLOvercookedEnvConfig,
    )


class OvercookedEnvInterface(MMARLEnvInterfaceBase):
    """
    Overcooked 环境接口：核心环境实现
    
    只包含核心的环境逻辑，不包含任何 hook mixin。
    如果需要 hook 功能，请使用 MMARLOvercookedEnv。
    """
    
    # ════════════════════════════════════════════════════════════════
    # 【必须赋值的变量】
    # ════════════════════════════════════════════════════════════════
    discrete: bool = True  # Overcooked 使用离散动作空间 (Discrete)
    max_cycles: int = 400  # 默认值，会被 cfg 覆盖
    
    library_env: PettingZooOvercookedEnv
    root_env: OvercookedEnv
    
    def __init__(self, cfg: "MMARLOvercookedEnvConfig"):
        """
        初始化 Overcooked 环境接口
        
        :param cfg: 环境配置对象
        """
        # 1. 生成环境（通过可 override 的方法）
        self.library_env, self.root_env = self._create_environments(cfg)
        
        # ════════════════════════════════════════════════════════════════
        # 【关键】从 cfg 同步 max_cycles 到 self.max_cycles
        # ════════════════════════════════════════════════════════════════
        # 类默认值 max_cycles=400，但 cfg 可能设置为其他值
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
        self, cfg: "MMARLOvercookedEnvConfig"
    ) -> tuple[PettingZooOvercookedEnv, OvercookedEnv]:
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
    ) -> tuple[PettingZooOvercookedEnv, OvercookedEnv]:
        """
        从 args 创建环境（供子类复用）
        
        子类可以重写 _create_environments，然后调用此方法复用封装逻辑。
        例如：可以在调用此方法前修改 args，注入 custom.env_override 等参数。
        
        :param args: 环境参数字典
        :return: (library_env, root_env) 元组
        """
        # 导入 PettingZooOvercookedEnv 和 OvercookedEnvConfig
        from harl.envs.overcooked.pettingzoo_overcooked_env import (
            PettingZooOvercookedEnv,
        )
        from harl.envs.overcooked.overcooked_env_config import OvercookedEnvConfig
        
        # 从 args 构造 OvercookedEnvConfig（排除 MMARL 内部字段）
        config_dict = {k: v for k, v in args.items() if not k.startswith("_mmarl_")}
        # 移除 events 字段（MMARL 使用 playbook_specs）
        if "events" in config_dict:
            del config_dict["events"]
        
        harl_cfg = OvercookedEnvConfig(**config_dict)
        library_env = PettingZooOvercookedEnv(harl_cfg)
        root_env: OvercookedEnv = library_env.root_env
        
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
        
        # 1. 将 actions 转换为字典格式（PettingZooOvercookedEnv 期望字典）
        # actions 是 list[GeneralActionType]，需要转换为 dict[str, int]
        acts_dict: dict[str, int] = {
            agent: int(action.flatten()[0]) if hasattr(action, "flatten") else int(action)
            for agent, action in zip(self.agents, actions)
        }
        
        # 2. 调用 library_env.step
        # 注意：PettingZooOvercookedEnv.step 返回的是元组格式
        obs_dict, rewards_dict, terminations_dict, truncations_dict, infos_dict = (
            self.library_env.step(acts_dict)
        )
        
        # 3. 处理截断（max_cycles）
        # 此时 cur_step 已经更新，可以正确判断是否达到 max_cycles
        if self.cur_step == self.max_cycles:
            # 修改 infos，标记为 bad_transition
            for agent in self.agents:
                infos_dict[agent]["bad_transition"] = True
            # 修改 truncations，标记所有智能体为截断
            truncations_dict = {agent: True for agent in self.agents}
        
        # 4. 合并 termination 和 truncation
        dones_dict = {
            agent: terminations_dict[agent] or truncations_dict[agent]
            for agent in self.agents
        }
        
        # 5. 转换格式：字典 → 列表
        observations = [obs_dict[agent] for agent in self.agents]
        rewards = [[rewards_dict[agent]] for agent in self.agents]  # 嵌套列表格式
        dones = [dones_dict[agent] for agent in self.agents]
        infos = [infos_dict[agent] for agent in self.agents]
        
        # 6. 获取共享观测（全局状态）
        global_state = self.library_env.state()
        share_observations = [global_state] * self.n_agents
        
        # 7. 返回结果
        return (
            observations,
            share_observations,
            rewards,
            dones,
            infos,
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
        
        # 调用 library_env.reset
        obs_dict, infos_dict = self.library_env.reset(seed=self._seed)
        
        # 转换格式：字典 → 列表
        observations = [obs_dict[agent] for agent in self.agents]
        
        # 获取共享观测（全局状态）
        global_state = self.library_env.state()
        share_observations = [global_state] * self.n_agents
        
        # 返回结果
        return (
            observations,
            share_observations,
            self.get_avail_actions(),
        )
    
    def close(self) -> None:
        """关闭环境"""
        self.library_env.close()
    
    def render(self) -> np.ndarray[Any, np.dtype[np.uint8]] | None:
        """渲染环境"""
        return self.library_env.render()
    
    def seed(self, seed: int) -> None:
        """设置随机种子"""
        self._seed = seed
        self.library_env.seed(seed)
    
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
        return self.library_env.observation_space[agent]
    
    def get_single_action_space(
        self, agent: str
    ) -> gym.spaces.Box | gym.spaces.Discrete:
        """获取单个智能体的动作空间"""
        return self.library_env.action_space[agent]
    
    def get_single_share_observation_space(self) -> gym.spaces.Box:
        """获取共享观测空间"""
        return self.library_env.share_observation_space[self.agents[0]]




