
import time
from typing import Any, final

from harl.common.llm_role import Role
from harl.envs.harl_env_llm import HarlEnvWithLLM
from harl.envs.sumo_llm.llm.sumo_llm_manager import PettingZooSumoLLMManager

from ..sumo.pettingzoo_sumo_env import (
    PettingZooSumoEnv,
    SumoEnvironmentPZWithGlobalState,
)


@final
class PettingZooSumoLLMEnv(PettingZooSumoEnv, HarlEnvWithLLM):
    # ────────────────────────────────────────────────────────────
    # 角色状态：agent_id -> Role；每个 episode 独立
    # ────────────────────────────────────────────────────────────
    llm_manager: PettingZooSumoLLMManager
    cur_roles: dict[str, Role]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.llm_manager = self._init_llm_manager()
        self.llm_frequency = 40
        self.cur_roles = {}
        # 预留给 stage-switch LLM 的接口；当前 env 不主动调用，供外部 rollout / compare 脚本接入。
        self.confirmed_stage = 'balanced'
        self.target_stage = 'balanced'
        self.stage_selector: Any | None = None
        self.last_stage_selector_output: Any | None = None

    def _init_llm_manager(self) -> PettingZooSumoLLMManager:
        return PettingZooSumoLLMManager(self, self.env, self.env.aec_env.env.env, None)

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

    def reset(self, *args, **kwargs):
        self.cur_roles = {}
        self.confirmed_stage = 'balanced'
        self.target_stage = 'balanced'
        self.last_stage_selector_output = None
        return super().reset(*args, **kwargs)

    def step(self, actions):
        # ════════════════════════════════════════════════════════
        # 周期性触发 LLM 角色分类（单次调用，所有节点合并 prompt）
        # 跳过 cur_step=0 的首次调用：t=0 obs 全 0，LLM 浪费 token。
        # ════════════════════════════════════════════════════════
        llm_fired = self.cur_step > 0 and self.cur_step % self.llm_frequency == 0
        if llm_fired:
            sumo_pz_env: SumoEnvironmentPZWithGlobalState = self._get_sumo_pz_env()
            obs_per_agent = [sumo_pz_env.observe(agent) for agent in self.agents]
            t0 = time.time()
            roles = self.llm_manager.execute_llm_all_agents(
                obs_per_agent, self.global_state
            )
            print(
                f"[sumo_llm_role] ts={self.cur_step}  "
                f"elapsed={time.time() - t0:.2f}s  "
                f"roles={ {k: v.value for k, v in roles.items()} }"
            )

        # ════════════════════════════════════════════════════════
        # 推进环境（cur_roles 当前不影响行为，行为同基类）
        # ════════════════════════════════════════════════════════
        obs, state, reward, terminated, info, available_actions = super().step(actions)

        # ════════════════════════════════════════════════════════
        # 注入 info：方便日志/训练 logger 抓 LLM 用量、当前角色和预留 stage 信息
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
