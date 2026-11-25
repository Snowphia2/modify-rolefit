"""Frozen fixed-controller evaluation, with raw traces and versioned provenance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from .backends import ElectricalBackend
from .controllers import FixedController, AdaptiveBenchController, load_selected_controller
from .metrics import Trace, score, signals_unsafe
from .specs import ScenarioSpec
from .provenance import save_provenance


def evaluate(spec: ScenarioSpec, controller: FixedController | AdaptiveBenchController, output: Path,
             checkpoint: Path | None = None, native_fmu: Path | None = None,
             native_communication_s: float = .0001, electrical_backend: str = "python",
             envpool_threads: int = 1) -> dict:
    # Do not overwrite earlier experimental evidence.
    output.mkdir(parents=True, exist_ok=False)
    (output/"scenario.json").write_text(json.dumps(spec.to_dict(), indent=2))
    save_provenance(output, spec.digest)
    started = time.monotonic()
    backend = None
    try:
        if electrical_backend not in {"python", "envpool"}:
            raise ValueError("Unknown electrical backend")
        if native_fmu is not None and electrical_backend != "python":
            raise ValueError("FMI and EnvPool options are mutually exclusive")
        if electrical_backend == "envpool":
            from .native_backend import native_backend
            backend = native_backend(spec, num_threads=envpool_threads)
            (output/"runtime_manifest.json").write_text(json.dumps(backend.runtime_manifest, indent=2))
        elif native_fmu is not None:
            if spec.map_id in {'GRID39-K5','GRID9-G4'} or spec.map_id.startswith('WEAKGRID'):
                from .fmu_mixed import FMUMixedBackend
                backend = FMUMixedBackend(spec,native_fmu,native_communication_s)
            else:
                from .fmu118 import FMUBackend118
                backend = FMUBackend118(spec, native_fmu, native_communication_s)
        else:
            backend = ElectricalBackend(spec)
        if hasattr(backend, "map_manifest"):
            (output/"map_manifest.json").write_text(json.dumps(backend.map_manifest, indent=2))
        signals = backend.observe() if native_fmu is not None and spec.map_id=='GRID118-A54' else backend.reset()
        if checkpoint is not None:
            if isinstance(controller, AdaptiveBenchController):
                raise ValueError("A frozen learned policy cannot also use adaptive control")
            from .policy import FrozenPolicy
            learned = FrozenPolicy(checkpoint, backend)
        else:
            learned = None
        adaptive = controller.bind(backend.baseline, 1) if isinstance(controller, AdaptiveBenchController) else None
        if adaptive:
            if controller.reference_hz != spec.task.reference_hz:
                raise ValueError("Adaptive reference and task reference differ")
            (output/"method_manifest.json").write_text(json.dumps(dict(method=controller.method,
                config=vars(controller), information="local_frequency_backward_difference_RoCoF_current_active_mask",
                inertia_rule="high_if_error_times_RoCoF_positive_low_if_negative_base_in_deadbands",
                damping_rule="d_low_plus_range_times_clipped_abs_error_over_scale",
                filtering="exact_first_order_factor_filter_with_physical_tau_seconds",
                bounds="M_D_factors_within_0.25_to_4", fidelity="self_defined_benchmark_baseline_not_published_reproduction"), indent=2))
        names = tuple(k for k in ("time", "frequency", "theta", "power", "voltage",
                                 "source_current_rms_a", "source_current_peak_a", "fault_active", "active_agents", "sg_mechanical_power_w",
                                 "wind_state", "wind_power", "wind_reactive", "wind_frequency", "wind_current_rms",
                                 "wind_current_peak", "wind_operating", "wind_power_command_w") if k in signals)
        history = {k: [signals[k][0].copy()] for k in names}
        params = adaptive.parameters(signals) if adaptive else controller.parameters(backend.baseline, 1)
        applied_history = []
        for _ in range(round(spec.task.end_s/spec.decision_s)):
            if learned is not None:
                params = learned.parameters(signals)
            elif adaptive is not None and applied_history:
                params = adaptive.parameters(signals)
            signals = backend.advance(params)
            applied_history.append(getattr(backend, "applied_parameters", params)[0].copy())
            for name in names:
                history[name].append(signals[name][0].copy())
            if backend.plant.first_slip[0] >= 0 or signals_unsafe(signals, spec.task):
                break
        arrays = {k: np.asarray(v) for k, v in history.items()}
        np.savez_compressed(output/"signals.npz", **arrays,
                            control_source_indices=getattr(backend, "control_indices", np.arange(backend.n_agents)),
                            applied_parameters=np.asarray(applied_history), parameter_time=arrays["time"][:-1])
        trace = Trace(arrays["time"], arrays["frequency"], arrays["theta"], arrays["power"],
                      arrays.get("voltage"), arrays.get("source_current_rms_a"), arrays.get("fault_active"), arrays.get("active_agents"))
        fault = next((e for e in spec.events if e.kind == "three_phase_ground_fault"), None)
        opened = backend.plant.actual_open[0]
        cleared = not fault or bool(np.all(opened >= 0))
        start_s = float(opened.max()) if fault and cleared else fault.on_s if fault else min((e.on_s for e in spec.events), default=0.)
        before_event_failure = bool(start_s >= arrays["time"][-1])
        if before_event_failure:
            start_s = float(arrays["time"][0])
        slip = float(backend.plant.first_slip[0]) if backend.plant.first_slip[0] >= 0 else None
        result = score(trace, spec.task, start_s=start_s, first_slip_s=slip, cleared=cleared)
        result.update(scenario_id=spec.scenario_id, scenario_sha256=spec.digest,
                      initialization=backend.initialization, controller=vars(controller),
                      wall_seconds=time.monotonic()-started, event_log=backend.event_log(),
                      backend=backend.runtime_manifest['backend'] if electrical_backend == "envpool" else "native_FMI2_CVODE_closed_loop" if native_fmu else "full_state_three_phase_33_adapted_SDIRK" if spec.map_id in {"GRID33-K2", "GRID33-K2-TIE"} else "existing_full_state_fast_adapter",
                      n_agents=backend.n_agents, n_monitored_sources=arrays["frequency"].shape[1])
        result["failed_before_metric_event"] = before_event_failure
        if native_fmu:
            result["fmi_communication_max_s"] = native_communication_s
            result["fmi_active_fault_communication_max_s"] = min(native_communication_s, .0001)
        (output/"result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        if checkpoint is not None:
            import hashlib
            result["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            result["controller"] = learned.method
            result["frozen_observation_contract"] = learned.observation_contract
            (output/"result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        return result
    except Exception as error:
        (output/"invalid.json").write_text(json.dumps(dict(type=type(error).__name__, error=str(error)), indent=2))
        raise
    finally:
        if backend is not None and hasattr(backend, "close"):
            backend.close()


def main() -> None:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("scenario", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--m-factor", type=float, default=1.)
    parser.add_argument("--d-factor", type=float, default=1.)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--adaptive-bench", action="store_true")
    parser.add_argument("--selected-control", type=Path)
    parser.add_argument("--electrical-backend", choices=("python", "envpool"), default="python")
    parser.add_argument("--envpool-threads", type=int, default=1)
    parser.add_argument("--native-fmu", type=Path)
    parser.add_argument("--native-communication", type=float, default=.0001)
    args = parser.parse_args()
    if args.adaptive_bench and (args.checkpoint or args.m_factor != 1. or args.d_factor != 1.):
        parser.error("Adaptive control uses its explicit config and cannot combine fixed factors/checkpoints")
    controller = AdaptiveBenchController() if args.adaptive_bench else FixedController(args.m_factor, args.d_factor)
    spec = ScenarioSpec.read(args.scenario)
    if args.selected_control:
        if args.adaptive_bench or args.checkpoint or args.m_factor != 1. or args.d_factor != 1.:
            parser.error("Selected controller cannot combine another controller override")
        controller = load_selected_controller(args.selected_control, spec.map_id)
    result = evaluate(spec, controller, args.output,
                      args.checkpoint, args.native_fmu, args.native_communication,
                      args.electrical_backend, args.envpool_threads)
    if args.selected_control:
        import hashlib
        result["validation_selection_artifact"] = str(args.selected_control.resolve())
        result["validation_selection_sha256"] = hashlib.sha256(args.selected_control.read_bytes()).hexdigest()
        (args.output/"result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
