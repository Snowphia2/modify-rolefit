"""
================================================================
MapdnLLMManager —— MAPDN 节点角色 LLM 调用器（单次批量版）
================================================================
职责：
- 每次触发时，把所有电力子区域节点（zone/sgen）的状态汇总成一条 prompt，
  **单次** LLM 调用
- LLM 输出 {agent_id: Role} dict（当前统一为三选一：常规/支撑/问题）
- 结果回填到 parent_env.cur_roles，env 自己决定怎么用（当前阶段：只存）

设计变迁：
- 最早：单次调用输出 {"skillset": "emergency_max"} 控制 should_use_max_action
- 之后：per-region 并行调用
- 现在：**单次调用**，所有节点合并进一个 prompt
  统一后：改为三分类（常规/支撑/问题），不再区分源头/恢复等时序语义
================================================================
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Union, final

import numpy as np

from harl.common.llm_role import LLMConfig as RoleLLMConfig
from harl.common.llm_role import MW_THREE_ROLE_SET, Role, ask_roles_batch
from harl.envs.harl_env_llm import LLMConfig, LLMManager
from harl.envs.mapdn_llm.inspect import dump_inspection
from harl.envs.mapdn.mapdn_env import (
    MapdnWrapperEnv,
    ObsType,
    StateType,
    VoltageControl,
)

if TYPE_CHECKING:
    from .mapdn_llm_env import MapdnLLMEnv


TEnv = MapdnWrapperEnv
TEnvRaw = VoltageControl


# ════════════════════════════════════════════════════════════════
# MapdnRegionSnapshot：单 region 的完整上下文
# ════════════════════════════════════════════════════════════════
@dataclass
class MapdnRegionSnapshot:
    """单个电力区域节点（zone/sgen）的"角色判断输入"全集。

    重要：vm_pu 直接从 powergrid.res_bus 抽取（不依赖 LLM 在 raw_obs 里猜索引）。
    raw_obs 仅作为兜底，LLM 不应该直接读 obs[X] 当任何字段用。
    """

    agent_id: str
    agent_idx: int
    n_agents: int
    cur_step: int

    # ── 显式抽取的电压字段（关键）──
    bus_id: int          # sgen 所在母线 id
    vm_pu: float         # 当前电压标幺值（0.95~1.05 为合规区间）
    in_range: bool       # 是否在合规区间内
    deviation: float     # vm_pu - 1.0，带符号；> 0 偏高，< 0 偏低

    raw_obs: list[float] # 兜底原始 obs 向量（结构不透明，LLM 不应直接索引）


# ════════════════════════════════════════════════════════════════
# Prompt 模板（MAPDN 语境化，多 region 合并）
# ════════════════════════════════════════════════════════════════
_PROMPT_HEADER = """
你是一位主动配电网（MAPDN）电压调控的分析师。下面给出当前时刻**所有**
电力子区域节点（zone/sgen）的状态快照。该任务的目标是让所有节点的
电压标幺值 (vm_pu) 维持在合规区间 [0.95, 1.05] 内。

请综合对比所有节点后，为每一个节点选一个角色（三选一）。

────────────────────────────────────────
## 三类角色定义（MAPDN 场景下）

- 常规节点：当前电压合规、偏离不大，且不是维持全局电压稳定的关键支撑节点。
- 支撑节点：当前自身仍可控，但承担关键稳压、调节或缓冲作用；它对周边节点保持合规很重要。
- 问题节点：当前电压已越限，或已逼近越限边界并明显拖累整体稳定性。

────────────────────────────────────────
## 所有节点快照（每个节点都直接给出 vm_pu，无需在 raw_obs 里猜索引）
""".strip()

_REGION_BLOCK_TEMPLATE = """
### 节点 {agent_id}  (idx={agent_idx}/{n_agents}, step={cur_step}, bus={bus_id})
- **vm_pu = {vm_pu:.4f}**    偏离 = {deviation:+.4f}    在合规区间内: {in_range_str}
""".rstrip()

_PROMPT_FOOTER = """
────────────────────────────────────────
## 判别要点（当前仅用于角色分类；reasoning 输出已关闭）

1. 先看 "在合规区间内" 字段：
   - True  → 当前合规
   - False → 当前越限（vm_pu < 0.95 或 > 1.05）

2. 先找"问题节点"：
   - 已越限的节点，优先判为 **问题节点**
   - 虽未越限，但接近边界（如 vm_pu < 0.96 或 > 1.04，|deviation| > 0.04）
     且有明显恶化风险的，也可判为 **问题节点**

3. 再找"支撑节点"：
   - 自身合规，但偏离较明显且仍在承担局部稳压、吸收波动、维持周边节点合规的关键作用
   - 它若继续恶化，周边节点更可能跟着出问题

4. 其余合规且作用不关键的，归为 **常规节点**。

""".strip()


def _build_region_block(snap: MapdnRegionSnapshot) -> str:
    return _REGION_BLOCK_TEMPLATE.format(
        agent_id=snap.agent_id,
        agent_idx=snap.agent_idx,
        n_agents=snap.n_agents,
        cur_step=snap.cur_step,
        bus_id=snap.bus_id,
        vm_pu=snap.vm_pu,
        deviation=snap.deviation,
        in_range_str="是" if snap.in_range else "否（越限）",
    )


def _build_batch_prompt(snapshots: dict[str, MapdnRegionSnapshot]) -> str:
    blocks = "\n".join(_build_region_block(s) for s in snapshots.values())
    return f"{_PROMPT_HEADER}\n{blocks}\n\n{_PROMPT_FOOTER}"


# ════════════════════════════════════════════════════════════════
# MapdnLLMManager：单次批量调用
# ════════════════════════════════════════════════════════════════
@final
class MapdnLLMManager(LLMManager[Any, TEnv, TEnvRaw, ObsType, StateType]):
    parent_env: "MapdnLLMEnv"

    def __init__(
        self,
        parent_env: Any,
        env: TEnv,
        real_env: TEnvRaw,
        llm_config: Union[LLMConfig, None],
    ):
        from .mapdn_llm_env import MapdnLLMEnv  # noqa: F401

        self.parent_env = parent_env
        super().__init__(parent_env, env, real_env, llm_config)
        self.token_usage = -1
        self.time_usage = -1
        self.last_prompt: str = ""
        self.last_response_raw: str = ""
        self.last_reasoning: dict[str, str] = {}
        # ── inspect 模式（JSON 落盘）的 episode 计数 ──
        # 通过 "cur_step 回退" 自动检测 episode 切换
        self._inspect_episode_idx: int = 0
        self._inspect_last_step: int = -1

    # ════════════════════════════════════════════════════════════
    # 新主路径：所有 region 一次批量调用
    # ════════════════════════════════════════════════════════════
    def execute_llm_all_agents(
        self, obses: list[ObsType], global_state: StateType
    ) -> dict[str, Role]:
        """把所有 region 的状态合并为一条 prompt，单次 LLM 调用，返回 {agent_id: Role}。"""
        agents = list(self.parent_env.agents)
        n_agents = self.parent_env.n_agents
        cur_step = self.parent_env.cur_step
        snapshots = {
            agent_id: self._snapshot_region(agent_id, idx, n_agents, cur_step, np.asarray(obs))
            for idx, (agent_id, obs) in enumerate(zip(agents, obses))
        }
        prompt = _build_batch_prompt(snapshots)
        self.last_prompt = prompt

        role_llm_cfg = RoleLLMConfig(
            model=self.llm_config.model,
            api_key=self.llm_config.api_key,
            base_url=self.llm_config.base_url,
        )

        try:
            result = ask_roles_batch(
                self.llm_client,
                role_llm_cfg,
                prompt,
                agents,
                allowed_roles=MW_THREE_ROLE_SET,
                fallback_role=Role.ROUTINE,
                # 角色只输出 roles；reasoning 输出约束暂时关闭。
                include_reasoning=False,
            )
        except Exception as e:
            print(f"[mapdn_llm_role] BATCH FAIL: {type(e).__name__}: {e}")
            self.token_usage = -1
            self.time_usage = -1
            self.last_response_raw = ""
            self.last_reasoning = {}
            self.parent_env.cur_roles = {}
            return {}

        self.token_usage = result.tokens
        self.time_usage = result.time_sec
        self.last_response_raw = result.response_raw
        self.last_reasoning = dict(getattr(result, "reasoning", {}))
        self.parent_env.cur_roles = result.roles

        # ── 调试落盘：LLM_ROLE_INSPECT_DIR 非空时写 JSON（含 sgen 电压） ──
        inspect_dir = os.environ.get("LLM_ROLE_INSPECT_DIR")
        if inspect_dir:
            self._dump_inspect(inspect_dir, result, agents)

        return result.roles

    def _dump_inspect(self, out_dir: str, result: Any, agent_ids: list[str]) -> None:
        """落盘当前 LLM 调用的现场快照（无 PNG，只 JSON + 电压数据）。"""
        cur_step = int(getattr(self.parent_env, "cur_step", 0))
        if 0 <= cur_step < self._inspect_last_step:
            self._inspect_episode_idx += 1
        self._inspect_last_step = cur_step

        dump_inspection(
            out_dir=out_dir,
            episode_idx=self._inspect_episode_idx,
            step=cur_step,
            real_env=self.real_env,
            agent_ids=agent_ids,
            prompt=result.prompt,
            response_raw=result.response_raw,
            roles={k: v.value for k, v in result.roles.items()},
            reasoning=getattr(result, "reasoning", {}),
        )

    def _snapshot_region(
        self,
        agent_id: str,
        agent_idx: int,
        n_agents: int,
        cur_step: int,
        obs: np.ndarray,
    ) -> MapdnRegionSnapshot:
        bus_id, vm_pu = self._read_sgen_voltage(agent_idx)
        in_range = 0.95 <= vm_pu <= 1.05
        return MapdnRegionSnapshot(
            agent_id=agent_id,
            agent_idx=agent_idx,
            n_agents=n_agents,
            cur_step=cur_step,
            bus_id=bus_id,
            vm_pu=vm_pu,
            in_range=in_range,
            deviation=vm_pu - 1.0,
            raw_obs=[float(x) for x in obs.flatten()],
        )

    def _read_sgen_voltage(self, sgen_idx: int) -> tuple[int, float]:
        """从 pandapower powergrid 读 sgen 所在母线的当前电压。

        路径：real_env.powergrid.sgen[idx].bus → res_bus.loc[bus, vm_pu]
        返回 (bus_id, vm_pu)；任一环节失败则返回 (-1, nan)。
        """
        try:
            pg = self.real_env.powergrid  # type: ignore[attr-defined]
            bus_id = int(pg.sgen.iloc[sgen_idx]["bus"])
            vm_pu = float(pg.res_bus.loc[bus_id, "vm_pu"])
            return bus_id, vm_pu
        except Exception as e:
            print(f"[mapdn_llm_role] 读 sgen {sgen_idx} 电压失败: {type(e).__name__}: {e}")
            return -1, float("nan")

    # ════════════════════════════════════════════════════════════
    # 旧抽象方法：保留以满足 LLMManager 抽象，但已弃用
    # ════════════════════════════════════════════════════════════
    def _from_obs_to_prompt(
        self, obses: list[ObsType], global_state: StateType
    ) -> str:
        raise NotImplementedError(
            "已弃用：mapdn_llm 改为批量调用，请使用 execute_llm_all_agents"
        )

    def _llm_decision_in_env(self, decisions: dict[str, Any]) -> None:
        # no-op：决策回填在 execute_llm_all_agents 内直接写 cur_roles
        return None
