"""IEEE39 RoleFit：本地角色规则、模式选择与冻结策略切换。"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import numpy as np

from config import FAST_OM_DIR, OUTPUT_ROOT, REWARD_METHODS

if __name__ == "__main__":
    sys.path.insert(0, str(FAST_OM_DIR))

from evaluate_cases import ALTERNATE_FAULT, EvaluationBackend, scenarios
from vsg_bench.backends import ElectricalBackend
from vsg_bench.metrics import Trace, score, signals_unsafe
from vsg_bench.policy import FrozenPolicy
from vsg_bench.specs import ScenarioSpec


Role = Literal["primary", "support_candidate", "limited"]
Mode = Literal["balanced", "redistribution", "stabilization"]
MODES: tuple[Mode, ...] = ("balanced", "redistribution", "stabilization")


@dataclass(frozen=True)
class NodeEvidence:
    source_slot: int
    frequency_hz: float
    peer_frequency_error_hz: float
    relative_angle_change_deg: float
    m_factor: float
    d_factor: float
    upward_headroom: float


@dataclass(frozen=True)
class GridEvidence:
    time_s: float
    fault_active: bool
    max_rated_frequency_error_hz: float
    frequency_spread_hz: float
    nodes: tuple[NodeEvidence, ...]


def collect_evidence(
    signals: dict, reference_hz: float, previous_relative_angle: np.ndarray | None,
    parameter_factors: np.ndarray, factor_limit: float, control_indices: np.ndarray,
) -> tuple[GridEvidence, np.ndarray]:
    frequency = signals["frequency"][0]
    theta = signals["theta"][0]
    relative_angle = theta - np.mean(theta)
    angle_change = (np.zeros_like(theta) if previous_relative_angle is None
                    else np.rad2deg(relative_angle - previous_relative_angle))
    peer_error = np.abs(frequency - np.median(frequency))
    nodes = tuple(
        NodeEvidence(int(slot), float(frequency[slot]), float(peer_error[slot]),
                     float(angle_change[slot]), float(m_factor), float(d_factor),
                     float(factor_limit - max(m_factor, d_factor)))
        for slot, (m_factor, d_factor) in zip(control_indices, parameter_factors, strict=True)
    )
    return GridEvidence(
        float(signals["time"][0]), bool(signals["fault_active"][0]),
        float(np.abs(frequency - reference_hz).max()), float(np.ptp(frequency)), nodes,
    ), relative_angle


def assign_roles(evidence: GridEvidence) -> tuple[Role, ...]:
    roles: list[Role] = []
    for node in evidence.nodes:
        stressed = node.peer_frequency_error_hz >= .010
        if stressed and node.upward_headroom <= .05:
            roles.append("limited")
        elif stressed or node.peer_frequency_error_hz >= .004 or abs(node.relative_angle_change_deg) >= .20:
            roles.append("support_candidate")
        else:
            roles.append("primary")
    return tuple(roles)


def select_mode(evidence: GridEvidence, roles: tuple[Role, ...]) -> Mode:
    if evidence.fault_active or evidence.max_rated_frequency_error_hz >= .10 or "limited" in roles:
        return "stabilization"
    if evidence.max_rated_frequency_error_hz >= .035 or "support_candidate" in roles:
        return "redistribution"
    return "balanced"


@dataclass(frozen=True)
class DecisionProviders:
    """API 接口预留在这两个可调用对象，当前默认均为本地同步规则。"""

    roles: Callable[[GridEvidence], tuple[Role, ...]] = assign_roles
    mode: Callable[[GridEvidence, tuple[Role, ...]], Mode] = select_mode


class FrozenSwitcher:
    def __init__(
        self, backend: ElectricalBackend, checkpoints: dict[Mode, Path], minimum_hold_s: float,
    ) -> None:
        self.policies = {mode: FrozenPolicy(path, backend) for mode, path in checkpoints.items()}
        self.current: Mode = "balanced"
        nominal = self.policies[self.current]
        self.adapter = nominal.adapter
        for policy in self.policies.values():
            if (policy.observation_contract != nominal.observation_contract
                    or policy.builder.config != nominal.builder.config
                    or policy.metadata["obs_dim"] != nominal.metadata["obs_dim"]
                    or policy.metadata["state_dim"] != nominal.metadata["state_dim"]):
                raise ValueError("三个模式必须使用兼容的 Fast-OM 观测和动作配置")
            # 同一条观测历史和 M/D 平滑状态连续跨过策略切换。
            policy.builder = nominal.builder
            policy.adapter = self.adapter
        self.minimum_hold_s = minimum_hold_s
        self.last_switch_s = 0.0

    def select(self, proposed: Mode, time_s: float) -> bool:
        if proposed == self.current:
            return False
        if proposed != "stabilization" and time_s - self.last_switch_s < self.minimum_hold_s - 1e-9:
            return False
        self.current = proposed
        self.last_switch_s = time_s
        return True

    def parameters(self, signals: dict) -> np.ndarray:
        return self.policies[self.current].parameters(signals)


def find_checkpoint(method: str) -> Path:
    candidates = [
        report.with_name("checkpoint.pt") for report in (OUTPUT_ROOT / method).glob("*/training_report.json")
        if report.with_name("checkpoint.pt").is_file()
    ]
    if len(candidates) != 1:
        raise ValueError(f"{method} 有 {len(candidates)} 个已完成检查点，请用对应模式的参数指定")
    return candidates[0]


def run(
    spec: ScenarioSpec, backend: ElectricalBackend, checkpoints: dict[Mode, Path], output: Path,
    interval_s: float, minimum_hold_s: float, providers: DecisionProviders,
) -> dict:
    interval_steps = round(interval_s / spec.decision_s)
    if interval_steps < 1 or abs(interval_steps * spec.decision_s - interval_s) > 1e-9:
        raise ValueError("推理间隔必须是仿真决策周期的正整数倍")
    output.mkdir(parents=True, exist_ok=False)
    (output / "scenario.json").write_text(json.dumps(spec.to_dict(), indent=2) + "\n")
    switcher = FrozenSwitcher(backend, checkpoints, minimum_hold_s)
    signals = backend.reset()
    fields = ("time", "frequency", "theta", "power", "voltage", "source_current_rms_a",
              "fault_active", "active_agents")
    history = {name: [signals[name][0].copy()] for name in fields}
    actions = []
    modes = []
    switch_count = 0
    previous_relative_angle = None
    previous_fault_active = False
    with (output / "decisions.jsonl").open("w") as trace:
        for step in range(round(spec.task.end_s / spec.decision_s)):
            fault_active = bool(signals["fault_active"][0])
            if step % interval_steps == 0 or fault_active != previous_fault_active:
                evidence, previous_relative_angle = collect_evidence(
                    signals, spec.task.reference_hz, previous_relative_angle,
                    switcher.adapter.factor ** switcher.adapter.command[0],
                    switcher.adapter.factor, backend.control_indices,
                )
                roles = providers.roles(evidence)
                proposed = providers.mode(evidence, roles)
                switched = switcher.select(proposed, evidence.time_s)
                switch_count += int(switched)
                trace.write(json.dumps({
                    "step": step, "evidence": asdict(evidence), "roles": roles,
                    "proposed_mode": proposed, "active_mode": switcher.current, "switched": switched,
                }) + "\n")
            previous_fault_active = fault_active
            parameters = switcher.parameters(signals)
            actions.append(parameters[0].copy())
            modes.append(switcher.current)
            signals = backend.advance(parameters)
            for name in fields:
                history[name].append(signals[name][0].copy())
            if backend.plant.first_slip[0] >= 0 or signals_unsafe(signals, spec.task):
                break

    arrays = {name: np.asarray(values) for name, values in history.items()}
    np.savez_compressed(
        output / "signals.npz", **arrays, applied_parameters=np.asarray(actions),
        parameter_time=arrays["time"][:-1], mode=np.asarray(modes),
        control_source_indices=backend.control_indices,
    )
    events = backend.event_log()
    fault = next((event for event in events if "actual_open_s" in event), None)
    cleared = fault is None or min(fault["actual_open_s"]) >= 0
    start_s = max(fault["actual_open_s"]) if fault is not None and cleared else min(
        (event.on_s for event in spec.events), default=0.0,
    )
    failed_before_event = start_s >= float(arrays["time"][-1])
    if failed_before_event:
        start_s = 0.0
    slip_s = float(backend.plant.first_slip[0])
    metrics = score(
        Trace(arrays["time"], arrays["frequency"], arrays["theta"], arrays["power"],
              voltage_v=arrays["voltage"], current_rms_a=arrays["source_current_rms_a"],
              fault_active=arrays["fault_active"],
              active_agents=arrays["active_agents"]),
        spec.task, start_s=start_s, first_slip_s=slip_s if slip_s >= 0 else None, cleared=cleared,
    )
    result = {
        **metrics,
        "scenario_id": spec.scenario_id,
        "scenario_sha256": spec.digest,
        "event_log": events,
        "failed_before_event": failed_before_event,
        "switch_count": switch_count,
        "mode_steps": dict(Counter(modes)),
        "decision_interval_s": interval_s,
        "minimum_hold_s": minimum_hold_s,
        "providers": {
            name: getattr(provider, "__name__", type(provider).__name__)
            for name, provider in (("roles", providers.roles), ("mode", providers.mode))
        },
        "checkpoints": {
            mode: {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for mode, path in checkpoints.items()
        },
    }
    (output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main() -> None:
    available_cases = scenarios()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=available_cases, default="bus31_50ms")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--decision-interval", type=float, default=.05)
    parser.add_argument("--minimum-hold", type=float, default=.20)
    for mode in MODES:
        parser.add_argument(f"--{mode}-checkpoint", type=Path)
    args = parser.parse_args()
    if (not np.isfinite([args.decision_interval, args.minimum_hold]).all()
            or args.decision_interval <= 0 or args.minimum_hold < 0):
        parser.error("推理间隔应为正有限值，最短驻留应为非负有限值")
    spec = available_cases[args.case]
    checkpoints = {
        mode: getattr(args, f"{mode}_checkpoint") or find_checkpoint(method)
        for mode, method in zip(MODES, REWARD_METHODS, strict=True)
    }
    if args.case == ALTERNATE_FAULT or args.case.startswith("source35_"):
        backend = EvaluationBackend(spec, bus16_matrices=OUTPUT_ROOT / "frozen_eval_v1" / "bus16_matrices")
    else:
        backend = ElectricalBackend(spec)
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%y%m%d-%H%M%S-%f")
    output = args.output or OUTPUT_ROOT / "rolefit_rollout" / f"{args.case}-{stamp}"
    result = run(spec, backend, checkpoints, output, args.decision_interval, args.minimum_hold, DecisionProviders())
    print(json.dumps({
        "output": str(output.resolve()), "reason": result["reason"],
        "switch_count": result["switch_count"], "mode_steps": result["mode_steps"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
