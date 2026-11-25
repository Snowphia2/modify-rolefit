from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from harl.common.llm_role import LLMConfig, Role, ask_stage_switch, build_client
from harl.envs.pettingzoo_mw_llm.llm.manager import (
    PettingZooMWLLMManager,
    _build_terrain_summary,
)


@dataclass
class StageSelectorOutput:
    """策略切换接口的输出：只负责建议 target_stage。"""

    target_stage: str
    reasoning: str = ''
    tokens: int = -1
    time_sec: float = -1.0
    prompt: str = ''
    response_raw: str = ''


class BaseStageSelector(ABC):
    mode: str

    @abstractmethod
    def select_target_stage(
        self,
        roles: dict[str, Role],
        current_stage: str,
        step_idx: int,
        obses: list[np.ndarray] | None = None,
    ) -> StageSelectorOutput:
        pass


class LLMStageSelector(BaseStageSelector):
    mode = 'llm'

    def __init__(self, cfg: LLMConfig, llm_manager: PettingZooMWLLMManager) -> None:
        self.client, self.cfg = build_client(cfg)
        self.llm_manager = llm_manager

    def _append_log(
        self,
        *,
        step_idx: int,
        current_stage: str,
        roles: dict[str, Role],
        result: Any,
    ) -> None:
        log_path = os.environ.get('STAGE_SWITCH_LLM_LOG_PATH')
        if not log_path:
            return
        payload = {
            'step': step_idx,
            'current_stage': current_stage,
            'roles': {agent_id: role.value for agent_id, role in sorted(roles.items())},
            'target_stage': result.stage.value,
            'reasoning': result.reasoning,
            'tokens': result.tokens,
            'time_sec': result.time_sec,
            'prompt': result.prompt,
            'response_raw': result.response_raw,
        }
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(payload, ensure_ascii=False) + '\n')

    def select_target_stage(
        self,
        roles: dict[str, Role],
        current_stage: str,
        step_idx: int,
        obses: list[np.ndarray] | None = None,
    ) -> StageSelectorOutput:
        prompt = build_stage_switch_prompt(
            step_idx=step_idx,
            current_stage=current_stage,
            roles=roles,
            llm_manager=self.llm_manager,
            obses=obses,
        )
        # 策略 LLM 只输出 target_stage；reasoning 输出约束暂时关闭。
        result = ask_stage_switch(self.client, self.cfg, prompt, include_reasoning=False)
        # 已保留 verbose 调试代码，但默认不再往终端打印；
        # prompt/response 现在统一落到结果文件里查看。
        # if os.environ.get('STAGE_SWITCH_LLM_VERBOSE'):
        #     print(f'[stage_switch_llm] PROMPT:\n{result.prompt}\n')
        #     print(f'[stage_switch_llm] RESPONSE: {result.response_raw}\n')
        self._append_log(
            step_idx=step_idx,
            current_stage=current_stage,
            roles=roles,
            result=result,
        )
        return StageSelectorOutput(
            target_stage=result.stage.value,
            reasoning=result.reasoning,
            tokens=result.tokens,
            time_sec=result.time_sec,
            prompt=result.prompt,
            response_raw=result.response_raw,
        )


class RuleByProblemCountStageSelector(BaseStageSelector):
    mode = 'rule_by_problem_count'

    def select_target_stage(
        self,
        roles: dict[str, Role],
        current_stage: str,
        step_idx: int,
        obses: list[np.ndarray] | None = None,
    ) -> StageSelectorOutput:
        problem_count = sum(1 for role in roles.values() if role == Role.PROBLEM)
        if problem_count <= 0:
            target_stage = 'balanced'
        elif problem_count == 1:
            target_stage = 'redistribution'
        else:
            target_stage = 'stabilization'
        return StageSelectorOutput(
            target_stage=target_stage,
            reasoning=(
                f'人工规则：问题节点数={problem_count}，'
                f'因此选择 {target_stage}'
            ),
        )


def build_mw_stage_selector(
    llm_manager: PettingZooMWLLMManager,
    llm_cfg: LLMConfig | None,
    mode: str = 'llm',
) -> BaseStageSelector:
    if mode == 'llm':
        if llm_cfg is None:
            raise RuntimeError('mode=llm 时 llm_cfg 不能为空')
        return LLMStageSelector(llm_cfg, llm_manager)
    if mode == 'rule_by_problem_count':
        return RuleByProblemCountStageSelector()
    raise RuntimeError(f'不支持的 stage selector mode: {mode}')


_STAGE_PROMPT_HEADER = """
你是一位「多智能体协作搬运」任务中的策略评审专家。下面给出当前时刻所有 walker 的空间布局、地形、包裹支撑关系、当前角色分配结果，以及控制器当前使用的 confirmed_stage。

你的任务不是重新给 walker 分角色，而是判断此刻更适合使用哪一种策略模型（target_stage）。

────────────────────────────────────────
## 环境与任务说明（MultiWalker，PettingZoo SISL）

- 当前有 {n_walkers} 个 walker 共同托举同一根 package 向右移动
- 单个 walker 失稳会拖累整体平衡与前进

可选策略模型只有三个：
- balanced: 整体较稳、没有问题节点主导时使用
- redistribution: 单个主要问题节点主导时使用
- stabilization: 两个及以上问题节点共同施压，或整体风险明显更高时使用

职责边界：
- 你只输出 `target_stage`
- 是否真正切换，由外部控制器决定
- 不要假设你知道真实故障注入时间窗，只看当前信息判断
""".rstrip()

_STAGE_TOPOLOGY_INTRO = """
────────────────────────────────────────
## 当前拓扑结构（空间布局）

说明：坐标 (x, y) 为 Box2D 仿真坐标系，1 单位的语义尺度约等于 1 米。

### 全局地形（本 episode 固定）
- 地形总长度: {total_length:.2f}
- 地形模式: {mode}
- 高度区间: [{min_height:.2f}, {max_height:.2f}]    起伏幅度: {height_range:.2f}

### Walker 空间布局
""".rstrip()

_STAGE_LAYOUT_TABLE_HEADER = """
| Walker     | 位置 (x, y)         | 脚下地形 y | 当前坡度 | 前方坡度 | 周围颠簸度 |
|------------|---------------------|------------|----------|----------|------------|
""".strip()

_STAGE_LAYOUT_TABLE_ROW = (
    "| {walker_id:<10} | ({pos_x:>5.2f}, {pos_y:>5.2f})    "
    "| {ground_y:>6.2f}   | {local_slope:>+6.3f} | {slope_ahead:>+6.3f} | {bumpiness:>6.3f}    |"
)

_STAGE_LAYOUT_TABLE_NOTE = """
  - 当前坡度=脚下 ±1 步差分；前方坡度=向右 5 步斜率；颠簸度=周围 ±3 步高度极差
  - 经验上 |坡度| > 0.3 可视为陡坡；颠簸度 > 1.0 可视为崎岖
""".strip()

_STAGE_SPACING_INTRO = """
### Walker 之间的相对间距（沿 x 方向）
""".strip()

_STAGE_SPACING_NOTE = """
  - 间距 < 1.5 往往偏拥挤；间距偏大本身不一定是风险，要结合支撑关系一起看
""".strip()

_STAGE_PACKAGE_BLOCK = """
### 共享包裹
- 位置: ({pkg_x:.2f}, {pkg_y:.2f})    倾斜角: {pkg_angle:+.3f} 弧度    长度: {pkg_length:.2f}
- 包裹两端 x 坐标: 左 = {pkg_left:.2f}，右 = {pkg_right:.2f}

  |倾角| > 0.3 视为危险倾斜
""".rstrip()

_STAGE_SUPPORT_INTRO = """
### Walker 与包裹的支撑关系（关键 ★）
""".strip()

_STAGE_SUPPORT_TABLE_HEADER = """
| Walker     | 距包裹中心 | 距包裹左端 | 距包裹右端 | 支撑覆盖率 | 状态        |
|------------|------------|------------|------------|------------|-------------|
""".strip()

_STAGE_SUPPORT_TABLE_ROW = (
    "| {walker_id:<10} | {pkg_offset_x:>+6.2f}    | {pkg_left_margin:>+6.2f}    "
    "| {pkg_right_margin:>+6.2f}    | {support_coverage:>6.2f}    | {status:<11} |"
)

_STAGE_SUPPORT_NOTE = """
  字段说明：
  - 左/右 margin：正数=仍在包裹下方；负数=已脱出对应边缘
  - support_coverage：0~1，1=完全覆盖，0.5=只覆盖一半，0=完全脱出；越低越接近脱出
""".strip()

_STAGE_ROLES_SECTION = """
────────────────────────────────────────
## 当前角色分配结果与控制状态

当前 step: {step_idx}
当前 confirmed_stage: {current_stage}

### 当前 roles
{role_lines}
""".rstrip()

_STAGE_DYNAMICS_INTRO = """
────────────────────────────────────────
## 所有 walker 当前动态状态
""".rstrip()

_STAGE_DYNAMICS_BLOCK_TEMPLATE = """
### Walker {walker_id}  (idx={walker_idx}/{n_walkers})
- 身体倾角: {hull_angle:+.3f} 弧度
- 线速度: vx={vel_x:+.3f}  vy={vel_y:+.3f}    是否摔倒: {fallen_str}
- 控制目标: target_v={target_v:.3f}  target_h={target_h:.3f}
- 当前角色: {role}
""".rstrip()

_STAGE_PROMPT_FOOTER = """
────────────────────────────────────────
## 工况判定规则

核心规则：
1. 若当前没有任何 walker 被标为"问题节点"，默认输出 `balanced`
2. 若当前恰好 1 个 walker 被标为"问题节点"，默认输出 `redistribution`
3. 若当前大于 1 个 walker 被标为"问题节点"，默认输出 `stabilization`

再做保守审查：
- 地形是否崎岖、是否上坡/下坡、是否会放大恢复难度
- walker 之间是否拥挤、掉队、支撑不均
- 包裹是否明显倾斜，是否已有 walker coverage 过低或脱出边缘

""".strip()

# reasoning 要求（当前关闭，仅保留备查）：
# - 必须引用 prompt 中出现过的具体字段或数字
# - 必须同时引用 roles 分布，以及至少一个地形/拓扑/支撑关系事实
# - 用中文一句话简洁说明


def _stage_support_status(topology: Any) -> str:
    if topology.support_coverage >= 0.95:
        return '完全支撑'
    if topology.support_coverage >= 0.7:
        return '支撑充分'
    if topology.support_coverage >= 0.4:
        return '支撑减半 ⚠'
    if topology.support_coverage > 0.0:
        return '几乎脱出 ⚠⚠'
    return '已脱出 ✗'


def _format_stage_topology_section(
    snapshots: dict[str, Any],
    terrain: Any,
    package: Any,
) -> str:
    mode = '困难（含障碍 / 坑 / 台阶）' if terrain.hardcore else '普通（仅起伏，无障碍）'
    intro = _STAGE_TOPOLOGY_INTRO.format(
        total_length=terrain.total_length,
        mode=mode,
        max_height=terrain.max_height,
        min_height=terrain.min_height,
        height_range=terrain.height_range,
    )

    rows = [_STAGE_LAYOUT_TABLE_HEADER]
    for snap in snapshots.values():
        topo = snap.topology
        rows.append(
            _STAGE_LAYOUT_TABLE_ROW.format(
                walker_id=snap.walker_id,
                pos_x=topo.pos_x,
                pos_y=topo.pos_y,
                ground_y=topo.ground_y,
                local_slope=topo.local_slope,
                slope_ahead=topo.slope_ahead,
                bumpiness=topo.bumpiness,
            )
        )
    layout_table = '\n'.join(rows)

    snaps_list = list(snapshots.values())
    spacing_lines = []
    for idx in range(len(snaps_list) - 1):
        cur, nxt = snaps_list[idx], snaps_list[idx + 1]
        dx = nxt.topology.pos_x - cur.topology.pos_x
        spacing_lines.append(f'- {cur.walker_id} → {nxt.walker_id}: {dx:.2f}')
    spacing_block = (
        f'{_STAGE_SPACING_INTRO}\n'
        + '\n'.join(spacing_lines)
        + f'\n\n  {_STAGE_SPACING_NOTE}'
        if spacing_lines
        else f'{_STAGE_SPACING_INTRO}\n（仅 1 个 walker，无邻居间距）'
    )

    pkg_half = package.length / 2.0
    package_block = _STAGE_PACKAGE_BLOCK.format(
        pkg_x=package.pos_x,
        pkg_y=package.pos_y,
        pkg_angle=package.angle,
        pkg_length=package.length,
        pkg_left=package.pos_x - pkg_half,
        pkg_right=package.pos_x + pkg_half,
    )

    # support_rows = [_STAGE_SUPPORT_TABLE_HEADER]
    # for snap in snapshots.values():
    #     topo = snap.topology
    #     support_rows.append(
    #         _STAGE_SUPPORT_TABLE_ROW.format(
    #             walker_id=snap.walker_id,
    #             pkg_offset_x=topo.pkg_offset_x,
    #             pkg_left_margin=topo.pkg_left_margin,
    #             pkg_right_margin=topo.pkg_right_margin,
    #             support_coverage=topo.support_coverage,
    #             status=_stage_support_status(topo),
    #         )
    #     )
    # support_block = (
    #     f'{_STAGE_SUPPORT_INTRO}\n'
    #     + '\n'.join(support_rows)
    #     + f'\n\n  {_STAGE_SUPPORT_NOTE}'
    # )

    return (
        f'{intro}\n'
        f'{layout_table}\n\n'
        f'  {_STAGE_LAYOUT_TABLE_NOTE}\n\n'
        f'{spacing_block}\n\n'
        f'{package_block}'
        # f'\n\n{support_block}'
    )


def _format_stage_roles_section(
    step_idx: int,
    current_stage: str,
    roles: dict[str, Role],
) -> str:
    if roles:
        role_lines = '\n'.join(
            f'- {agent_id}: {role.value}' for agent_id, role in sorted(roles.items())
        )
    else:
        role_lines = '- 没有获取，请根据已知情况判断工况'
    return _STAGE_ROLES_SECTION.format(
        step_idx=step_idx,
        current_stage=current_stage,
        role_lines=role_lines,
    )


def _format_stage_dynamics_section(
    snapshots: dict[str, Any],
    roles: dict[str, Role],
) -> str:
    blocks = []
    for snap in snapshots.values():
        dynamics = snap.dynamics
        role_obj = roles.get(snap.walker_id)
        blocks.append(
            _STAGE_DYNAMICS_BLOCK_TEMPLATE.format(
                walker_id=snap.walker_id,
                walker_idx=snap.walker_idx,
                n_walkers=snap.n_walkers,
                hull_angle=dynamics.hull_angle,
                vel_x=dynamics.vel_x,
                vel_y=dynamics.vel_y,
                fallen_str='是' if dynamics.is_fallen else '否',
                target_v=dynamics.target_v,
                target_h=dynamics.target_h,
                role=role_obj.value if role_obj is not None else '未获取',
            )
        )
    return f'{_STAGE_DYNAMICS_INTRO}\n' + '\n'.join(blocks)


def build_stage_switch_prompt(
    step_idx: int,
    current_stage: str,
    roles: dict[str, Role],
    llm_manager: PettingZooMWLLMManager,
    obses: list[np.ndarray] | None = None,
) -> str:
    agents = list(llm_manager.parent_env.agents)
    package = llm_manager._snapshot_package()
    if obses is None:
        obses = [np.zeros(0, dtype=np.float32) for _ in agents]
    snapshots = {
        agent_id: llm_manager._snapshot_walker(
            agent_id,
            idx,
            len(agents),
            np.asarray(obs),
            package,
        )
        for idx, (agent_id, obs) in enumerate(zip(agents, obses))
    }
    terrain = _build_terrain_summary(llm_manager.real_env)
    header = _STAGE_PROMPT_HEADER.format(n_walkers=len(agents))
    topology = _format_stage_topology_section(snapshots, terrain, package)
    roles_section = _format_stage_roles_section(step_idx, current_stage, roles)
    # dynamics_section = _format_stage_dynamics_section(snapshots, roles)
    return (
        f'{header}\n\n'
        f'{topology}\n\n'
        f'{roles_section}\n\n'
        # f'{dynamics_section}\n\n'
        f'{_STAGE_PROMPT_FOOTER}'
    )
