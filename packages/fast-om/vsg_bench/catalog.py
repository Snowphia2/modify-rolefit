"""Deterministic published bench lists with distinct electrical scenario splits."""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
from pathlib import Path

from .specs import EventSpec, ScenarioSpec, TaskSpec
from .suite import Suite, assert_disjoint


def grid118_suite(split: str) -> Suite:
    if split not in {"train", "validation", "test"}:
        raise ValueError("Unknown catalog split")
    nodes = {"train": (8, 59), "validation": (15, 54), "test": (21, 80)}[split]
    amplitudes = {"train": (10., 20.), "validation": (15.,), "test": (5., 25.)}[split]
    faults = {"train": (.05, .1), "validation": (.075,), "test": (.125, .15)}[split]
    # The pulse ends at 15s: a common 45s horizon preserves the specified
    # minimum 30s observation after every final electrical removal.
    task = TaskSpec(end_s=45.)
    scenarios = []
    for bus in nodes:
        for amplitude in amplitudes:
            for pulse in (False, True):
                label = "pulse5s" if pulse else "step"
                identity = f"118_{split}_bus{bus}_load{amplitude:g}MW_{label}"
                event = EventSpec("load", "load_z", bus, 10., 15. if pulse else None, amplitude=amplitude)
                scenarios.append(ScenarioSpec(identity, "GRID118-A54", (event,), task,
                    assumptions=("constant_impedance_nominal_MW_at_initial_voltage", "all_VSG_Z0_equals_Z1")))
    for duration in faults:
        identity = f"118_{split}_fault69_{round(duration*1000)}ms"
        event = EventSpec("fault", "three_phase_ground_fault", 69, 10., 10.+duration)
        scenarios.append(ScenarioSpec(identity, "GRID118-A54", (event,), task))
    # An explicit source command change is not misnamed a physical wind trip.
    delta = {"train": -20., "validation": -30., "test": -40.}[split]
    scenarios.append(ScenarioSpec(f"118_{split}_source69_delta{delta:g}MW", "GRID118-A54",
                                  (EventSpec("source", "source_power", 69, 10., amplitude=delta),), task))
    return Suite(f"grid118_electrical_v2_{split}", split, tuple(scenarios))


def grid118_extended_suite(split: str) -> Suite:
    """v3 adds switching, source exits and composed electrical disturbances.

    These are declared benchmark adaptations, not paper-identical scenarios.
    Line candidates are screened independently by the catalog writer.
    """
    base = grid118_suite(split)
    scenarios = list(base.scenarios)
    task = base.scenarios[0].task
    lines = {"train": (1, 2), "validation": (3,), "test": (4, 5)}[split]
    source_buses = {"train": (54, 59), "validation": (69,), "test": (65, 80)}[split]
    durations = {"train": (.05, .1), "validation": (.075,), "test": (.125, .15)}[split]
    for line, duration in zip(lines, durations):
        for restore in (False, True):
            label = "restore5s" if restore else "permanent"
            event = EventSpec("line", "line_trip", line, 10., 15. if restore else None,
                              unit="branch_index")
            scenarios.append(ScenarioSpec(f"118_{split}_line{line}_{label}", "GRID118-A54",
                (event,), task, assumptions=("finite_1Mohm_series_contact_retains_PI_shunts_and_states",)))
        # The fault branch is commanded clear while a separate series line
        # opens. Fault contact current-zero completion is logged independently.
        events = (EventSpec("fault", "three_phase_ground_fault", 69, 10., 10.+duration),
                  EventSpec("post_fault_line", "line_trip", line, 10.+duration, unit="branch_index"))
        scenarios.append(ScenarioSpec(f"118_{split}_fault69_{round(duration*1000)}ms_line{line}",
            "GRID118-A54", events, task, integration_s=.0001,
            assumptions=("fault_removal_and_permanent_line_open_are_separate_contacts",
                         "fault_clear_command_and_line_open_at_same_timestamp")))
    for bus in source_buses:
        scenarios.append(ScenarioSpec(f"118_{split}_source{bus}_exit", "GRID118-A54",
            (EventSpec("source_exit", "source_trip", bus, 10.),), task, integration_s=.0001,
            assumptions=("finite_1Mohm_source_contact_preserves_inductor_state",
                         "source_setpoint_zero_after_exit_no_reconnection",
                         "operating_source_metrics_and_learner_masks")))
    nodes = {"train": (8, 59), "validation": (15, 54), "test": (21, 80)}[split]
    magnitude = {"train": 10., "validation": 15., "test": 20.}[split]
    for transfer in (False, True):
        label = "transfer_staggered" if transfer else "increase_simultaneous"
        events = (EventSpec("load_a", "load_z", nodes[0], 10., amplitude=magnitude),
                  EventSpec("load_b", "load_z", nodes[1], 15. if transfer else 10.,
                            amplitude=-magnitude if transfer else magnitude))
        scenarios.append(ScenarioSpec(f"118_{split}_load_multi_{label}", "GRID118-A54", events,
            task, assumptions=("constant_impedance_nominal_MW_at_initial_voltage",
                               "nominal_equal_MW_transfer_not_equal_actual_dynamic_power")))
    return Suite(f"grid118_electrical_v3_{split}", split, tuple(scenarios))


def screen_lines118(line_numbers: tuple[int, ...]) -> list[dict]:
    """Connectivity and balanced PQ/PV proxy, not a droop transient gate."""
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from openmodelica_vsg.ieee118.network import load_case, solve_power_flow, ZREF
    case = load_case()
    records = []
    for number in line_numbers:
        if not 1 <= number <= len(case["branch"]):
            raise ValueError("Line screening index is outside the branch table")
        branches = np.delete(case["branch"], number-1, axis=0)
        nodes = branches[:, :2].astype(int)-1
        graph = csr_matrix((np.ones(2*len(nodes)),
                            (np.r_[nodes[:, 0], nodes[:, 1]], np.r_[nodes[:, 1], nodes[:, 0]])), shape=(118, 118))
        components, _ = connected_components(graph, directed=False)
        proxy = {k: v.copy() for k, v in case.items()}
        proxy["branch"][number-1, 2] = 1e6/ZREF
        voltage, _, residual = solve_power_flow(proxy)
        if components != 1 or residual > 1e-8:
            raise ValueError("Line candidate fails connectivity/power-flow screening")
        records.append(dict(branch_index=number, buses=case["branch"][number-1, :2].astype(int).tolist(),
                            operational_connected_components=int(components),
                            proxy_power_flow_residual_pu=residual,
                            proxy_voltage_min_pu=float(abs(voltage).min()),
                            proxy_voltage_max_pu=float(abs(voltage).max()),
                            scope="PQ_PV_proxy_finite_contact_PI_shunts_retained_not_EMT_droop_feasibility"))
    return records


def write_catalog(output: Path, version: str = "v3") -> dict:
    if version not in {"v2", "v3"}:
        raise ValueError("Unknown catalog version")
    build = grid118_suite if version == "v2" else grid118_extended_suite
    suites = tuple(build(s) for s in ("train", "validation", "test"))
    assert_disjoint(suites)
    screened = screen_lines118((1, 2, 3, 4, 5)) if version == "v3" else []
    output.mkdir(parents=True, exist_ok=False)
    for suite in suites:
        (output/f"{suite.split}.json").write_text(json.dumps(dict(suite_id=suite.suite_id,
            split=suite.split, scenarios=[s.to_dict() for s in suite.scenarios]), indent=2))
    report = dict(version=version, map="GRID118-A54", counts={s.split: len(s.scenarios) for s in suites},
                  status="configuration_only_requires_per_scenario_native_gates",
                  exclusions=["communication", "charging_station"],
                  numeric_validation="not_yet_all_cases", line_screening=screened,
                  minimum_observation_after_final_command_s=30.,
                  switching_contact_resistance_ohm=1e6)
    (output/"manifest.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--version", choices=("v2", "v3"), default="v3")
    args = parser.parse_args()
    print(json.dumps(write_catalog(args.output, args.version), indent=2))


if __name__ == "__main__":
    main()
