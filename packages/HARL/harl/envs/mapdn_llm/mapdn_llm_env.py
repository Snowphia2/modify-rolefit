"""
================================================================
MapdnLLMEnv —— 带 LLM 节点角色分类的 MAPDN 环境
================================================================
每 llm_frequency 步，对每个电力子区域节点（zone/sgen）并行调一次 LLM，
输出 {稳定 / 风险 / 恢复 / 源头} 四类角色之一，结果存到 self.cur_roles。

当前阶段：**只存不用** —— env.step() 的行为与基类 MapdnHARLEnv
完全一致，cur_roles 不影响策略执行。

历史：之前的版本通过 LLM 输出 {"skillset": "emergency_max"} 控制
should_use_max_action（强制全部动作为最大值）。该路径已彻底替换为
节点角色分类，相关 dead code 已清除。
================================================================
"""

import time
from typing import Any, final

import numpy as np

from harl.common.llm_role import Role
from harl.envs.harl_env_llm import HarlEnvWithLLM
from harl.envs.mapdn.mapdn_env import ActionType, MapdnHARLEnv

from .mapdn_llm_manager import MapdnLLMManager


@final
class MapdnLLMEnv(MapdnHARLEnv, HarlEnvWithLLM):
    llm_manager: MapdnLLMManager

    # ────────────────────────────────────────────────────────────
    # 角色状态：agent_id -> Role；每个 episode 独立
    # ────────────────────────────────────────────────────────────
    cur_roles: dict[str, Role]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.llm_manager = self._init_llm_manager()
        self.llm_frequency = 20
        self.cur_roles = {}
        # 预留给 stage-switch LLM 的接口；当前 env 不主动调用，供外部 rollout / compare 脚本接入。
        self.confirmed_stage = "balanced"
        self.target_stage = "balanced"
        self.stage_selector: Any | None = None
        self.last_stage_selector_output: Any | None = None
        self.stage_prompt_context: dict[str, Any] = {
            "scenario": getattr(self.env.args, "scenario", ""),
            "disturbance_summary": "",
            "current_case_label": "",
            "checkpoint_mapping_note": "",
        }

    def _init_llm_manager(self) -> MapdnLLMManager:
        return MapdnLLMManager(self, self.env, self.env.real_env, None)

    def render(self):
        # ── 禁用电力网络可视化 ──
        # 父类 MapdnHARLEnv.render 会调 pyglet，在 headless 环境（无 X display）
        # 必崩。我们做 LLM 角色分类不需要电力网络图，直接返回 None。
        # HARL Runner 在 render 模式会调用 self.envs.render()，返回 None 是 OK 的。
        return None

    def set_stage_selector(self, selector: Any | None) -> None:
        """预留接口：由外部脚本注入 stage selector。"""
        self.stage_selector = selector

    def set_confirmed_stage(self, stage: str) -> None:
        """预留接口：由外部控制器回填当前确认阶段。"""
        self.confirmed_stage = stage

    def set_target_stage(self, stage: str, selector_output: Any | None = None) -> None:
        """预留接口：记录最近一次 selector 给出的 target_stage。"""
        self.target_stage = stage
        self.last_stage_selector_output = selector_output

    def set_stage_prompt_context(self, context: dict[str, Any] | None) -> None:
        """预留接口：补充 stage prompt 所需的环境说明/工况说明。"""
        if not context:
            return
        self.stage_prompt_context.update(context)

    def get_stage_prompt_context(self) -> dict[str, Any]:
        """返回 stage prompt 的补充上下文；未接线字段先保持空串占位。"""
        return dict(self.stage_prompt_context)

    def reset(self, *args, **kwargs):
        self.cur_roles = {}
        self.confirmed_stage = "balanced"
        self.target_stage = "balanced"
        self.last_stage_selector_output = None
        return super().reset(*args, **kwargs)

    def step(self, actions: ActionType):
        # ════════════════════════════════════════════════════════
        # 周期性触发 LLM 角色分类（单次调用，所有节点合并 prompt）
        # 跳过 cur_step=0 的首次调用：初始电压无信息量
        # ════════════════════════════════════════════════════════
        llm_fired = self.cur_step > 0 and self.cur_step % self.llm_frequency == 0
        if llm_fired:
            obs_per_agent = self.env.real_env.get_obs()
            t0 = time.time()
            roles = self.llm_manager.execute_llm_all_agents(
                obs_per_agent, self.global_state
            )
            print(
                f"[mapdn_llm_role] ts={self.cur_step}  "
                f"elapsed={time.time() - t0:.2f}s  "
                f"roles={ {k: v.value for k, v in roles.items()} }"
            )

        # ════════════════════════════════════════════════════════
        # 推进环境（cur_roles 当前不影响行为，actions 原样传给 super）
        # ════════════════════════════════════════════════════════
        obs, state, reward, terminated, info, available_actions = super().step(
            np.array(actions.flatten().tolist())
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
            info[agent]["llm_confirmed_stage"] = self.confirmed_stage
            info[agent]["llm_target_stage"] = self.target_stage
        info = self.unwrap(info)

        return obs, state, reward, terminated, info, available_actions
