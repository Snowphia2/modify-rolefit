"""
================================================================
PettingZooSumoLLMManager —— SUMO 节点角色 LLM 调用器（批量版）
================================================================
职责：
- 每次触发时，把**所有**信号节点的状态汇总成一条 prompt，**单次** LLM 调用
- LLM 输出 {agent_id: Role} dict（当前统一为三选一：常规/支撑/问题）
- 结果回填到 parent_env.cur_roles，env 自己决定怎么用（当前阶段：只存）

设计变迁：
- 最早：单次调用，输出 {"skillset": "lane_close"} 控制全局信号方案
- 之后：N 次并行调用（per-agent），每节点独立判角色
- 现在：**单次批量调用**，所有节点合并进一个 prompt
  统一后：改为三分类（常规/支撑/问题），不再区分源头/恢复等时序语义

副作用：
- token 单次更大（约 N 倍）；
- 失败不再有"单节点级别"的隔离——一次挂全挂
- 但少了线程池调度和 N 倍 HTTP 往返开销
================================================================
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Union, final

import numpy as np

from harl.common.llm_role import (
    LLMConfig as RoleLLMConfig,
    MW_THREE_ROLE_SET,
    Role,
    ask_roles_batch,
)
from harl.envs.harl_env_llm import LLMConfig, LLMManager
from harl.envs.sumo.pettingzoo_sumo_env import ObsType, StateType, TEnv, TEnvRaw
from harl.envs.sumo_llm.inspect import dump_inspection

if TYPE_CHECKING:
    from ..pettingzoo_sumo_llm_env import PettingZooSumoLLMEnv


# ════════════════════════════════════════════════════════════════
# SumoNodeSnapshot：单节点的完整上下文（一个 dataclass 装齐所有字段）
# ════════════════════════════════════════════════════════════════
@dataclass
class SumoNodeSnapshot:
    """单个交通信号节点的"角色判断输入"全集。"""

    node_id: str
    num_green_phases: int
    current_phase: int
    incoming_lanes: list[str]
    outgoing_lanes: list[str]
    incoming_lane_lengths: list[float]
    outgoing_lane_lengths: list[float]
    lane_density: list[float]   # 与 incoming_lanes 等长（0~1）
    lane_queue: list[float]     # 与 incoming_lanes 等长（0~1）
    raw_obs: list[float]


# ════════════════════════════════════════════════════════════════
# Prompt 模板（SUMO 语境化、手写）
#   - 头部：任务说明 + 3 类角色定义
#   - 中部：所有节点列表（每节点一段）
#   - 尾部：判别提示
# ════════════════════════════════════════════════════════════════
_PROMPT_HEADER = """
你是一位资深的城市交通调度分析师。下面给出当前路网中**所有**交通信号节点
的状态快照。请综合对比所有节点后，为每一个节点选一个角色（三选一）。

────────────────────────────────────────
## 三类角色定义（SUMO 路网场景下）

- 常规节点：当前运行平稳，既不是明显瓶颈，也不是维持局部放行的关键支撑路口。
- 支撑节点：当前承担关键疏导或承接作用；它本身未必异常，但对周边排队消散、路网稳定很重要。
- 问题节点：当前确有明显拥堵、排队累积、密度偏高或放行失衡，正在直接拖累局部或全局交通状态。

────────────────────────────────────────
## 所有节点快照
""".strip()

_NODE_BLOCK_TEMPLATE = """
### 节点 {node_id}
- 信号绿灯相位数 : {num_green_phases}      当前相位索引: {current_phase}
- 入向车道数     : {n_in}      出向车道数: {n_out}
- 入向车道长度   : {incoming_lane_lengths}
- 出向车道长度   : {outgoing_lane_lengths}
- 入向密度(0~1)  : {lane_density}
- 入向排队(0~1)  : {lane_queue}
- 原始 obs 向量  : {raw_obs}
""".rstrip()

_PROMPT_FOOTER = """
────────────────────────────────────────
## 判别要点（请综合对比所有节点后再判断）

1. 先找出"问题节点"：密度高、排队明显、入向能力持续压过出向能力，或已形成局部瓶颈。
2. 再找"支撑节点"：它本身未必拥堵，但处在关键承接、分流、消队位置；若它失稳，周边会更快恶化。
3. 剩下没有明显异常、也不是关键承接位的，归为"常规节点"。

如果当前所有节点都很平稳（密度和排队都较低），可以全部标为"常规节点"。
""".strip()


def _build_node_block(snap: SumoNodeSnapshot) -> str:
    return _NODE_BLOCK_TEMPLATE.format(
        node_id=snap.node_id,
        num_green_phases=snap.num_green_phases,
        current_phase=snap.current_phase,
        n_in=len(snap.incoming_lanes),
        n_out=len(snap.outgoing_lanes),
        incoming_lane_lengths=[round(x, 1) for x in snap.incoming_lane_lengths],
        outgoing_lane_lengths=[round(x, 1) for x in snap.outgoing_lane_lengths],
        lane_density=[round(x, 3) for x in snap.lane_density],
        lane_queue=[round(x, 3) for x in snap.lane_queue],
        raw_obs=[round(x, 3) for x in snap.raw_obs],
    )


def _build_batch_prompt(snapshots: dict[str, SumoNodeSnapshot]) -> str:
    """把所有节点的 snapshot 拼成单条 prompt。"""
    blocks = "\n".join(_build_node_block(snap) for snap in snapshots.values())
    return f"{_PROMPT_HEADER}\n{blocks}\n\n{_PROMPT_FOOTER}"


# ════════════════════════════════════════════════════════════════
# PettingZooSumoLLMManager：单次批量调用
# ════════════════════════════════════════════════════════════════
@final
class PettingZooSumoLLMManager(LLMManager[Any, TEnv, TEnvRaw, ObsType, StateType]):
    parent_env: "PettingZooSumoLLMEnv"

    def __init__(
        self,
        parent_env: Any,
        env: TEnv,
        real_env: TEnvRaw,
        llm_config: Union[LLMConfig, None],
    ):
        from ..pettingzoo_sumo_llm_env import PettingZooSumoLLMEnv  # noqa: F401

        self.parent_env = parent_env
        super().__init__(parent_env, env, real_env, llm_config)
        # ── inspect 模式（落盘 PNG + JSON）的 episode 计数 ──
        # 通过 "cur_step 回退" 自动检测 episode 切换
        self._inspect_episode_idx: int = 0
        self._inspect_last_step: int = -1
        self.last_prompt: str = ''
        self.last_response_raw: str = ''
        self.last_reasoning: dict[str, str] = {}

    # ════════════════════════════════════════════════════════════
    # 新主路径：所有 agent 一次批量调用
    # ════════════════════════════════════════════════════════════
    def execute_llm_all_agents(
        self, obses: list[ObsType], global_state: StateType
    ) -> dict[str, Role]:
        """把所有 agent 的状态合并为一条 prompt，单次 LLM 调用，返回 {agent_id: Role}。

        结果同步回填到 parent_env.cur_roles。
        副作用：更新 self.token_usage / self.time_usage（供 env 写 info）。
        """
        # 统一走 parent_env，避免 aec_to_parallel_wrapper 接口不一致
        agents = list(self.parent_env.agents)
        snapshots = {
            agent_id: self._snapshot_node(agent_id, np.asarray(obs))
            for agent_id, obs in zip(agents, obses)
        }
        prompt = _build_batch_prompt(snapshots)

        try:
            result = ask_roles_batch(
                self.llm_client,
                RoleLLMConfig(
                    model=self.llm_config.model,
                    api_key=self.llm_config.api_key,
                    base_url=self.llm_config.base_url,
                ),
                prompt,
                agents,
                allowed_roles=MW_THREE_ROLE_SET,
                fallback_role=Role.ROUTINE,
                # 角色只输出 roles；reasoning 输出约束暂时关闭。
                include_reasoning=False,
            )
        except Exception as e:
            print(f"[sumo_llm_role] BATCH FAIL: {type(e).__name__}: {e}")
            self.token_usage = -1
            self.time_usage = -1
            self.last_prompt = prompt
            self.last_response_raw = ''
            self.last_reasoning = {}
            self.parent_env.cur_roles = {}
            return {}

        self.token_usage = result.tokens
        self.time_usage = result.time_sec
        self.last_prompt = result.prompt
        self.last_response_raw = result.response_raw
        self.last_reasoning = dict(getattr(result, 'reasoning', {}))
        self.parent_env.cur_roles = result.roles

        # ── 调试落盘：LLM_ROLE_INSPECT_DIR 非空时写 PNG + JSON ──
        inspect_dir = os.environ.get("LLM_ROLE_INSPECT_DIR")
        if inspect_dir:
            self._dump_inspect(inspect_dir, result)

        return result.roles

    def _dump_inspect(self, out_dir: str, result: Any) -> None:
        """落盘当前 LLM 调用的现场快照。

        sumo 的渲染链：parent_env.env.aec_env.env.env  → SumoEnvironment
        其实就是 self.real_env.env（PZ wrapper → 底层 sumo_rl env）。
        """
        cur_step = int(getattr(self.parent_env, "cur_step", 0))
        # cur_step 回退 = 新 episode
        if 0 <= cur_step < self._inspect_last_step:
            self._inspect_episode_idx += 1
        self._inspect_last_step = cur_step

        # real_env = SumoEnvironmentPZ；.env = SumoEnvironment（有 render→ndarray）
        sumo_rl_env = getattr(self.real_env, "env", self.real_env)

        dump_inspection(
            out_dir=out_dir,
            episode_idx=self._inspect_episode_idx,
            step=cur_step,
            sumo_rl_env=sumo_rl_env,
            prompt=result.prompt,
            response_raw=result.response_raw,
            roles={k: v.value for k, v in result.roles.items()},
            reasoning=getattr(result, "reasoning", {}),
        )

    def _snapshot_node(self, agent_id: str, obs: np.ndarray) -> SumoNodeSnapshot:
        """从 real_env 抽取单节点的拓扑 + 动态快照。

        路径说明：
            self.real_env       = SumoEnvironmentPZWithGlobalState  (PZ wrapper)
            self.real_env.env   = SumoEnvironment                    (真正的 sumo_rl env)
            traffic_signals 在最底层 SumoEnvironment 上
        """
        ts = self.real_env.env.traffic_signals[agent_id]  # type: ignore[attr-defined]
        raw_obs = [float(x) for x in obs.flatten()]
        lane_count = len(ts.lanes)
        dynamic_start = ts.num_green_phases + 1
        dynamic_end = dynamic_start + 2 * lane_count
        if len(raw_obs) >= dynamic_end:
            lane_density = raw_obs[dynamic_start : dynamic_start + lane_count]
            lane_queue = raw_obs[dynamic_start + lane_count : dynamic_end]
        else:
            # 仅为兼容非默认 observation；当前 SUMO compare 不会走该分支。
            lane_density = [float(x) for x in ts.get_lanes_density()]
            lane_queue = [float(x) for x in ts.get_lanes_queue()]
        return SumoNodeSnapshot(
            node_id=agent_id,
            num_green_phases=ts.num_green_phases,
            current_phase=ts.green_phase,
            incoming_lanes=list(ts.lanes),
            outgoing_lanes=list(ts.out_lanes),
            incoming_lane_lengths=[float(ts.lanes_length[ln]) for ln in ts.lanes],
            outgoing_lane_lengths=[float(ts.lanes_length[ln]) for ln in ts.out_lanes],
            lane_density=lane_density,
            lane_queue=lane_queue,
            raw_obs=raw_obs,
        )

    # ════════════════════════════════════════════════════════════
    # 旧抽象方法：保留以满足 LLMManager 抽象，但已弃用
    # ════════════════════════════════════════════════════════════
    def _from_obs_to_prompt(
        self, obses: list[ObsType], global_state: StateType
    ) -> str:
        raise NotImplementedError(
            "已弃用：sumo_llm 改为批量调用，请使用 execute_llm_all_agents"
        )

    def _llm_decision_in_env(self, decisions: dict[str, Any]) -> None:
        # no-op：决策回填在 execute_llm_all_agents 内直接写 cur_roles
        return None
