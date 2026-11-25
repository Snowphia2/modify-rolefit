"""Immutable split manifests and whole-controller validation selection."""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .controllers import FixedController, AdaptiveBenchController, load_selected_controller
from .evaluate import evaluate
from .specs import ScenarioSpec


@dataclass(frozen=True)
class Suite:
    suite_id: str
    split: str
    scenarios: tuple[ScenarioSpec, ...]

    def __post_init__(self):
        if self.split not in {"train", "validation", "test", "probe"} or not self.suite_id:
            raise ValueError("Explicit suite split is required")
        if not self.scenarios or len({s.split_digest for s in self.scenarios}) != len(self.scenarios):
            raise ValueError("Suite needs unique scenarios")
        if len({s.scenario_id for s in self.scenarios}) != len(self.scenarios):
            raise ValueError("Scenario identities must be unique within a suite")

    @classmethod
    def read(cls, path: Path):
        raw = json.loads(path.read_text())
        return cls(raw["suite_id"], raw["split"], tuple(ScenarioSpec.from_dict(s) for s in raw["scenarios"]))


def assert_disjoint(suites: tuple[Suite, ...]) -> None:
    seen: dict[str, str] = {}
    for suite in suites:
        for scenario in suite.scenarios:
            key = scenario.split_digest
            if key in seen:
                raise ValueError(f"Physical scenario overlap: {seen[key]} and {suite.split}")
            seen[key] = suite.split


def summarize(results: list[dict]) -> dict:
    if not results:
        raise ValueError("Cannot summarize an empty suite")
    success = [r["recovered"] for r in results]
    duration = [r["settled_time_s"] for r in results if r["settled_time_s"] is not None]
    horizon = [r.get("censoring_horizon_s", r["end_s"]-r["start_s"]) for r in results]
    censored = [r["settled_time_s"] if r["settled_time_s"] is not None else h
                for r, h in zip(results, horizon)]
    return dict(scenarios=len(results), recovered_rate=float(np.mean(success)),
                survived_rate=float(np.mean([r["survived"] for r in results])),
                settled_success_mean_s=float(np.mean(duration)) if duration else None,
                settled_success_p90_s=float(np.percentile(duration, 90)) if duration else None,
                restricted_mean_time_s=float(np.mean(censored)),
                abnormal_mean_s=float(np.mean([r["abnormal_time_s"] for r in results])),
                frequency_ise_mean_hz2_s=float(np.mean([r["frequency_ise_hz2_s"] for r in results])),
                invalid_count=0)


def run_suite(suite: Suite, controller: FixedController | AdaptiveBenchController, output: Path, checkpoint: Path | None = None,
              electrical_backend: str = "python", envpool_threads: int = 1) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    (output/"suite.json").write_text(json.dumps(dict(suite_id=suite.suite_id, split=suite.split,
        scenarios=[s.to_dict() for s in suite.scenarios]), indent=2))
    results, invalid = [], []
    for scenario in suite.scenarios:
        try:
            options = dict(electrical_backend=electrical_backend,envpool_threads=envpool_threads) if electrical_backend!='python' else {}
            results.append(evaluate(scenario, controller, output/scenario.scenario_id, checkpoint, **options))
        except Exception as error:
            invalid.append(dict(scenario_id=scenario.scenario_id, type=type(error).__name__,
                                error=str(error), artifact=str(output/scenario.scenario_id)))
    summary = summarize(results) if results else dict(scenarios=0, recovered_rate=None,
        survived_rate=None, settled_success_mean_s=None, settled_success_p90_s=None,
        restricted_mean_time_s=None, abnormal_mean_s=None, frequency_ise_mean_hz2_s=None)
    summary.update(requested_scenarios=len(suite.scenarios), invalid_count=len(invalid),
                   invalid_scenarios=invalid, rate_denominator="valid_scored_scenarios",
                   execution_complete=len(results)+len(invalid) == len(suite.scenarios))
    summary.update(suite_id=suite.suite_id, split=suite.split)
    if electrical_backend!= "python": summary.update(electrical_backend=electrical_backend,envpool_threads=envpool_threads)
    (output/"aggregate.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary


def tune_fixed(suite: Suite, factors: tuple[float, ...], output: Path,
               electrical_backend: str = "python", envpool_threads: int = 1) -> dict:
    if suite.split != "validation":
        raise ValueError("Fixed controller selection requires a validation suite, never test")
    if len({s.map_id for s in suite.scenarios}) != 1:
        raise ValueError("Tune one map at a time")
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for i, m in enumerate(factors):
        for j, d in enumerate(factors):
            controller = FixedController(m, d)
            options = dict(electrical_backend=electrical_backend,envpool_threads=envpool_threads) if electrical_backend!='python' else {}
            report = run_suite(suite, controller, output/f"candidate_{i}_{j}", **options)
            # Failed integrations/capability errors cannot improve a controller
            # by silently removing its difficult scenarios from the denominator.
            key = (report["invalid_count"], -(report["recovered_rate"] or 0.), -(report["survived_rate"] or 0.),
                   report["abnormal_mean_s"] if report["abnormal_mean_s"] is not None else float("inf"),
                   report["frequency_ise_mean_hz2_s"] if report["frequency_ise_mean_hz2_s"] is not None else float("inf"))
            if report["invalid_count"]:
                # JSON must remain finite. Invalid candidates are ineligible,
                # but all their diagnostics are retained for the audit.
                records.append(dict(m_factor=m, d_factor=d, selection_key=None,
                                    eligible=False, invalid_count=report["invalid_count"]))
                continue
            records.append(dict(m_factor=m, d_factor=d, selection_key=key, eligible=True, invalid_count=0))
    eligible = [r for r in records if r["eligible"]]
    if not eligible:
        (output/"selection_failure.json").write_text(json.dumps(dict(reason="all_candidates_invalid", candidates=records), indent=2))
        raise ValueError("No fixed candidate completed all validation scenarios")
    selected = min(eligible, key=lambda r: r["selection_key"])
    result = dict(selection_split="validation", controller=selected, candidates=records,
                  criterion="recovery_rate_then_survival_then_abnormal_time_then_frequency_ISE",
                  map_id=suite.scenarios[0].map_id)
    (output/"selected_fixed.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def tune_adaptive(suite: Suite, candidates: tuple[AdaptiveBenchController, ...], output: Path) -> dict:
    if suite.split != "validation":
        raise ValueError("Adaptive parameter selection requires validation, never test")
    if not candidates or len({s.map_id for s in suite.scenarios}) != 1:
        raise ValueError("Adaptive tuning requires candidates and a single map")
    encoded = [json.dumps(vars(c), sort_keys=True, allow_nan=False) for c in candidates]
    if len(set(encoded)) != len(encoded):
        raise ValueError("Duplicate adaptive candidates")
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for index, controller in enumerate(candidates):
        report = run_suite(suite, controller, output/f"candidate_{index}")
        eligible = report["invalid_count"] == 0
        key = (-report["recovered_rate"], -report["survived_rate"], report["abnormal_mean_s"],
               report["frequency_ise_mean_hz2_s"]) if eligible else None
        records.append(dict(controller=vars(controller), eligible=eligible,
                            invalid_count=report["invalid_count"], selection_key=key))
    valid = [r for r in records if r["eligible"]]
    if not valid:
        (output/"selection_failure.json").write_text(json.dumps(dict(reason="all_candidates_invalid", candidates=records), indent=2))
        raise ValueError("No adaptive candidate completed all validation scenarios")
    selected = min(valid, key=lambda r: r["selection_key"])
    result = dict(selection_split="validation", controller=selected["controller"], candidates=records,
        criterion="recovery_rate_then_survival_then_abnormal_time_then_frequency_ISE",
        map_id=suite.scenarios[0].map_id, method="ADAPTIVE_BENCH_SIGN_ROCOF")
    (output/"selected_adaptive.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--electrical-backend", choices=("python", "envpool"), default="python")
    parser.add_argument("--envpool-threads", type=int, default=1)
    parser.add_argument("--tune-factors", nargs="+", type=float)
    parser.add_argument("--adaptive-bench", action="store_true")
    parser.add_argument("--selected-control", type=Path)
    args = parser.parse_args()
    suite = Suite.read(args.suite)
    selected = None
    if args.selected_control:
        if args.checkpoint or args.tune_factors or args.adaptive_bench:
            parser.error("Selected controller cannot combine another controller override")
        if len({s.map_id for s in suite.scenarios}) != 1:
            parser.error("Selected controller evaluates a single map")
        selected = load_selected_controller(args.selected_control, suite.scenarios[0].map_id)
    if args.adaptive_bench and (args.checkpoint or args.tune_factors):
        parser.error("Adaptive feedback cannot combine checkpoint or fixed parameter tuning")
    if args.tune_factors:
        if args.checkpoint:
            parser.error("Tuning fixed parameters cannot accept a learned checkpoint")
        result = tune_fixed(suite, tuple(args.tune_factors), args.output, args.electrical_backend,args.envpool_threads)
    else:
        result = run_suite(suite, selected or (AdaptiveBenchController() if args.adaptive_bench else FixedController()), args.output, args.checkpoint,args.electrical_backend,args.envpool_threads)
    if args.selected_control:
        import hashlib
        result["validation_selection_artifact"] = str(args.selected_control.resolve())
        result["validation_selection_sha256"] = hashlib.sha256(args.selected_control.read_bytes()).hexdigest()
        (args.output/"aggregate.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2))
    if result.get("invalid_count", 0):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
