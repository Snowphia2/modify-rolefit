from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from harl.envs.pettingzoo_mw_llm.llm.manager import PettingZooMWLLMManager


@dataclass
class MWLLMTriggerDecision:
    triggered: bool
    reason: str = ''
    abs_package_angle_rad: float = 0.0
    angle_triggered: bool = False
    detach_triggered: bool = False
    detached_walkers: list[str] = field(default_factory=list)


class MWLLMRuntimeTrigger:
    """MultiWalker 运行时补充触发器。

    规则：
    - |package.angle| >= angle_threshold_rad 时，按“越阈值边沿”触发
    - 任一 walker 已脱出包裹边缘，或 support_coverage 极低时，按“进入脱队状态边沿”触发
    - 两者取或；恢复正常后会自动重置，允许后续再次触发
    - cooldown_steps 只用于抑制过近的重复调用；若边沿发生在 cooldown 内，会被挂起到 cooldown 结束后再触发一次
    """

    def __init__(
        self,
        *,
        angle_threshold_rad: float = 0.1,
        detach_coverage_threshold: float = 0.05,
        cooldown_steps: int = 20,
    ) -> None:
        self.angle_threshold_rad = angle_threshold_rad
        self.detach_coverage_threshold = detach_coverage_threshold
        self.cooldown_steps = cooldown_steps
        self._prev_angle_over = False
        self._prev_detached_walkers: set[str] = set()
        self._pending_angle_trigger = False
        self._pending_detached_walkers: set[str] = set()

    def evaluate(
        self,
        llm_manager: PettingZooMWLLMManager,
        obses: list[np.ndarray],
        cur_step: int,
        last_llm_step: int | None,
    ) -> MWLLMTriggerDecision:
        package = llm_manager._snapshot_package()
        abs_angle = abs(float(package.angle))
        angle_over = abs_angle >= self.angle_threshold_rad

        agents = list(llm_manager.parent_env.agents)
        current_detached_walkers: set[str] = set()
        for idx, (agent_id, obs) in enumerate(zip(agents, obses)):
            snapshot = llm_manager._snapshot_walker(
                agent_id,
                idx,
                len(agents),
                np.asarray(obs),
                package,
            )
            topo = snapshot.topology
            if (
                topo.support_coverage <= self.detach_coverage_threshold
                or topo.pkg_left_margin < 0.0
                or topo.pkg_right_margin < 0.0
            ):
                current_detached_walkers.add(agent_id)

        # ── 边沿检测：进入异常时挂起；恢复正常时自动重置 ──
        if angle_over and not self._prev_angle_over:
            self._pending_angle_trigger = True
        if not angle_over:
            self._pending_angle_trigger = False

        newly_detached = current_detached_walkers - self._prev_detached_walkers
        if newly_detached:
            self._pending_detached_walkers |= newly_detached
        self._pending_detached_walkers &= current_detached_walkers

        cooldown_active = (
            last_llm_step is not None
            and last_llm_step >= 0
            and cur_step - last_llm_step < self.cooldown_steps
        )
        if cooldown_active:
            self._prev_angle_over = angle_over
            self._prev_detached_walkers = set(current_detached_walkers)
            return MWLLMTriggerDecision(
                triggered=False,
                abs_package_angle_rad=abs_angle,
            )

        angle_triggered = self._pending_angle_trigger and angle_over
        detached_walkers = sorted(self._pending_detached_walkers)
        detach_triggered = bool(detached_walkers)

        self._prev_angle_over = angle_over
        self._prev_detached_walkers = set(current_detached_walkers)

        if not angle_triggered and not detach_triggered:
            return MWLLMTriggerDecision(
                triggered=False,
                abs_package_angle_rad=abs_angle,
            )

        reasons: list[str] = []
        if angle_triggered:
            reasons.append(
                f'angle edge abs={abs_angle:.3f}rad >= {self.angle_threshold_rad:.3f}rad'
            )
        if detach_triggered:
            walkers_str = ','.join(detached_walkers)
            reasons.append(
                'detach enter walkers='
                f'{walkers_str} '
                f'(coverage<={self.detach_coverage_threshold:.2f} or margin<0)'
            )

        self._pending_angle_trigger = False
        self._pending_detached_walkers.clear()

        return MWLLMTriggerDecision(
            triggered=True,
            reason='; '.join(reasons),
            abs_package_angle_rad=abs_angle,
            angle_triggered=angle_triggered,
            detach_triggered=detach_triggered,
            detached_walkers=detached_walkers,
        )


def build_mw_llm_runtime_trigger(
    *,
    angle_threshold_rad: float = 0.1,
    detach_coverage_threshold: float = 0.05,
    cooldown_steps: int = 20,
) -> MWLLMRuntimeTrigger:
    return MWLLMRuntimeTrigger(
        angle_threshold_rad=angle_threshold_rad,
        detach_coverage_threshold=detach_coverage_threshold,
        cooldown_steps=cooldown_steps,
    )
