"""Frozen-controller duration scans retaining nonmonotonic pass/fail evidence."""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
import math
import hashlib
from pathlib import Path

from .controllers import FixedController, AdaptiveBenchController, load_selected_controller
from .evaluate import evaluate
from .specs import ScenarioSpec


def frontier_summary(durations: list[float], passed: list[bool]) -> dict:
    if len(durations) != len(passed) or not durations or durations[0] != 0:
        raise ValueError("Frontier scan must include zero and matching outcomes")
    if any(not math.isfinite(d) or d < 0 for d in durations):
        raise ValueError("Frontier durations must be finite and nonnegative")
    if any(b <= a for a, b in zip(durations, durations[1:])):
        raise ValueError("Durations must be unique and increasing")
    first_failure = next((i for i, ok in enumerate(passed) if not ok), None)
    continuous = durations[-1] if first_failure is None else durations[first_failure-1] if first_failure > 0 else None
    maximum = max((d for d, ok in zip(durations, passed) if ok), default=None)
    nonmonotonic = first_failure is not None and any(passed[first_failure+1:])
    return dict(continuous_through_s=continuous, maximum_tested_pass_s=maximum,
                first_failure_s=durations[first_failure] if first_failure is not None else None,
                upper_scan_passed=bool(passed[-1]), nonmonotonic=nonmonotonic,
                boundary_kind="lower_bound" if first_failure is None else "sampled_interval" if first_failure > 0 else "zero_case_failed",
                exact_CCT_claim=False)


def scan(spec: ScenarioSpec, durations: list[float], output: Path, checkpoint: Path | None = None,
         controller: FixedController | AdaptiveBenchController = FixedController(), *,
         electrical_backend: str = 'envpool', envpool_threads: int = 1) -> dict:
    if electrical_backend not in {'envpool','python'} or type(envpool_threads) is not int or envpool_threads<1:
        raise ValueError('Explicit supported backend and positive threads required')
    faults = [e for e in spec.events if e.kind == "three_phase_ground_fault"]
    if len(faults) != 1:
        raise ValueError("Duration scan requires exactly one fault in its template")
    if any(d < 0 or not d < spec.task.end_s-faults[0].on_s for d in durations):
        raise ValueError("Duration outside finite task window")
    # Validate ordering before producing any outputs.
    frontier_summary(durations, [True]*len(durations))
    if any(abs((faults[0].on_s+d)*10000-round((faults[0].on_s+d)*10000)) > 1e-7 for d in durations):
        raise ValueError("Clearing commands must align to the 100us contact clock")
    if checkpoint and isinstance(controller, AdaptiveBenchController):
        raise ValueError("Duration scan cannot combine adaptive and frozen learned control")
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for duration in durations:
        events = tuple(replace(e, off_s=e.on_s+duration) if e.kind == "three_phase_ground_fault" else e
                       for e in spec.events if duration > 0 or e.kind != "three_phase_ground_fault")
        scenario = replace(spec, events=events, scenario_id=f"{spec.scenario_id}_duration{duration:.4f}")
        try:
            result = evaluate(scenario, controller, output/scenario.scenario_id, checkpoint,
                electrical_backend=electrical_backend,envpool_threads=envpool_threads)
            if duration > 0:
                contacts = [e for e in result["event_log"] if e.get("event_id") == faults[0].event_id and "actual_open_s" in e]
                if len(contacts) != 1:
                    raise ValueError("Fault scan artifact lacks actual per-phase contact times")
                opened = contacts[0]["actual_open_s"]
                cleared = min(opened) >= 0
                actual = [t-faults[0].on_s if t >= 0 else None for t in opened]
            else:
                cleared, actual = True, [0., 0., 0.]
            passed = (result["survived"] and result["safety_pass"] and cleared
                      if spec.task.mode == "survival" else result["recovered"])
            records.append(dict(duration_command_s=duration, actual_phase_durations_s=actual,
                                artifact=str((output/scenario.scenario_id).resolve()),
                                actual_max_duration_s=max(actual) if cleared else None,
                                requested_post_command_observation_s=spec.task.end_s-faults[0].on_s-duration,
                                observed_post_actual_clear_s=max(0., result["end_s"]-faults[0].on_s-max(actual)) if cleared else None,
                                status="scored", passed=bool(passed), **result))
        except Exception as error:
            records.append(dict(duration_command_s=duration, status="invalid", passed=None,
                                error_type=type(error).__name__, error=str(error),
                                artifact=str(output/scenario.scenario_id)))
    invalid = sum(r["status"] == "invalid" for r in records)
    boundary = (frontier_summary(durations, [r["passed"] for r in records]) if not invalid else
                dict(continuous_through_s=None, maximum_tested_pass_s=None, first_failure_s=None,
                     upper_scan_passed=None, nonmonotonic=None, boundary_kind="unqualified_invalid_cases", exact_CCT_claim=False))
    report = dict(template=spec.to_dict(), checkpoint=str(checkpoint) if checkpoint else None,
                  electrical_backend=electrical_backend,envpool_threads=envpool_threads,
                  numerical_qualification_complete=False,boundary_evidence='fast_backend_scan_only',
                  checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint else None,
                  controller=vars(controller), invalid_count=invalid,
                  outcome_field="survived_and_safety_and_cleared" if spec.task.mode == "survival" else "recovered",
                  zero_case="fault_removed_other_events_retained",
                  event_schedule="nonfault_events_keep_template_times",
                  **boundary, scenarios=records)
    if checkpoint:
        first = next((r for r in records if r["status"] == "scored"), None)
        report["controller"] = first["controller"] if first else "frozen_checkpoint_unexecuted"
    (output/"frontier.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("scenario", type=Path)
    parser.add_argument("--durations", type=float, nargs="+", required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--m-factor", type=float, default=1.)
    parser.add_argument("--d-factor", type=float, default=1.)
    parser.add_argument("--selected-control", type=Path)
    parser.add_argument("--adaptive-bench", action="store_true")
    parser.add_argument('--electrical-backend',choices=('envpool','python'),default='envpool')
    parser.add_argument('--envpool-threads',type=int,default=1)
    args = parser.parse_args()
    if (args.selected_control or args.adaptive_bench) and (args.checkpoint or args.m_factor != 1. or args.d_factor != 1.):
        parser.error("One explicit controller configuration is required")
    if args.selected_control and args.adaptive_bench:
        parser.error("Selected and default adaptive controllers cannot combine")
    spec = ScenarioSpec.read(args.scenario)
    controller = (load_selected_controller(args.selected_control, spec.map_id) if args.selected_control else
                  AdaptiveBenchController() if args.adaptive_bench else FixedController(args.m_factor, args.d_factor))
    result = scan(spec, args.durations, args.output, args.checkpoint, controller,
        electrical_backend=args.electrical_backend,envpool_threads=args.envpool_threads)
    print(json.dumps({k: v for k, v in result.items() if k != "scenarios"}, indent=2))
    if result["invalid_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
