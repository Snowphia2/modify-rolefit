"""
================================================================
PettingZooMWLLMEnv —— 带 LLM 节点角色分类的 MultiWalker 环境
================================================================
每 llm_frequency 步，对每个 walker（agent）并行调一次 LLM，
输出 {稳定 / 风险 / 恢复 / 源头} 四类角色之一，结果存到 self.cur_roles。

当前阶段：**只存不用** —— env.step() 的行为与基类 PettingZooMWEnv
完全一致，cur_roles 不影响策略执行。

历史：之前的版本通过 LLM 输出 {"target_vs": [...]} 直接控制 walker
目标速度。该路径已彻底替换为节点角色分类，相关 dead code 已清除。
================================================================
"""

import time
from typing import Any, Union, final

from harl.common.llm_role import Role
from harl.envs.harl_env_llm import HarlEnvWithLLM

from ..pettingzoo_mw.pettingzoo_mw_env import (
    ActionType,
    AllAgentActionAvailableType,
    ObsType,
    PettingZooMWEnv,
    StateType,
)
from .llm.manager import PettingZooMWLLMManager


@final
class PettingZooMWLLMEnv(PettingZooMWEnv, HarlEnvWithLLM):
    # ────────────────────────────────────────────────────────────
    # 角色状态：agent_id -> Role；每个 episode 独立
    # ────────────────────────────────────────────────────────────
    cur_roles: dict[str, Role]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.llm_manager = self._init_llm_manager()
        self.llm_frequency = 50
        self.cur_roles = {}

    def _init_llm_manager(self) -> PettingZooMWLLMManager:
        return PettingZooMWLLMManager(self, self.env, self.raw_env.env, None)

    def render(self):
        # ── 禁用 walker 可视化 ──
        # 父类 PettingZooMWEnv.render 会调 pygame，在 headless 环境必崩。
        # 我们做 LLM 角色分类不需要 walker 动画，直接返回 None。
        # HARL Runner 在 render 模式会调用 self.envs.render()，返回 None 是 OK 的。
        return None

    def step(
        self, actions: ActionType
    ) -> tuple[
        list[ObsType],
        list[StateType],
        list[list[float]],
        list[bool],
        list[dict[str, Any]],
        Union[AllAgentActionAvailableType, None],
    ]:
        # ════════════════════════════════════════════════════════
        # 推进环境（cur_roles 当前不影响行为）
        # ════════════════════════════════════════════════════════
        obs, state, reward, terminated, info, available_actions = super().step(actions)

        # ════════════════════════════════════════════════════════
        # 周期性触发 LLM 角色分类（单次调用，所有 walker 合并 prompt）
        # 跳过 cur_step=0 的首次调用：那时所有 walker 还在初始位置，
        # 数据无信息量，让 LLM 浪费 token；从第二次触发开始才有意义。
        # ════════════════════════════════════════════════════════
        llm_fired = self.cur_step > 0 and self.cur_step % self.llm_frequency == 0
        if llm_fired:
            t0 = time.time()
            roles = self.llm_manager.execute_llm_all_agents(obs, state[0])
            print(
                f"[mw_llm_role] ts={self.cur_step}  "
                f"elapsed={time.time() - t0:.2f}s  "
                f"roles={ {k: v.value for k, v in roles.items()} }"
            )

        # ════════════════════════════════════════════════════════
        # 注入 info：方便日志/训练 logger 抓 LLM 用量和当前角色
        # ════════════════════════════════════════════════════════
        info = self.wrap(info)
        for agent in self.agents:
            if llm_fired and self.llm_manager.token_usage > 0:
                info[agent]["llm_token_usage"] = self.llm_manager.token_usage
                info[agent]["llm_time_usage"] = self.llm_manager.time_usage
            else:
                info[agent]["llm_token_usage"] = -1
                info[agent]["llm_time_usage"] = -1
            if agent in self.cur_roles:
                info[agent]["llm_role"] = self.cur_roles[agent].value
        info = self.unwrap(info)

        return obs, state, reward, terminated, info, available_actions
