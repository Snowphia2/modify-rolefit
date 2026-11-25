"""Save an independently versioned mixed39 initial-limit candidate, without replacing its runtime."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from vsg_bench.mixed39 import Mixed39Circuit
from vsg_bench.operating_limits import audit_operating_limits,clip_voltage_setpoints_to_bus_limits,solve_reactive_limited_point
from vsg_bench.experiment import write_json
from vsg_bench.provenance import save_provenance


def prepare(output: Path):
    circuit=Mixed39Circuit();original=circuit.case
    voltage_case,voltage_changes=clip_voltage_setpoints_to_bus_limits(original)
    candidate=solve_reactive_limited_point(voltage_case)
    audit=audit_operating_limits(candidate.case,candidate.point)
    vsg_power=abs(candidate.point.bus_generation_mva[circuit.gen_buses[circuit.control_indices]])
    output=output.resolve();output.mkdir(parents=True,exist_ok=False)
    save_provenance(output,original.source_sha256)
    np.savez_compressed(output/'candidate.npz',bus=candidate.case.bus,gen=candidate.case.gen,branch=candidate.case.branch,
        voltage=candidate.point.voltage_pu,generation_mva=candidate.point.bus_generation_mva)
    report=dict(map_id='GRID39-K5_LIMITED_INITIAL_CANDIDATE',original_map=circuit.metadata(),
        original_limit_audit=audit_operating_limits(original,circuit.operating_point),candidate_limit_audit=audit,
        voltage_setpoint_changes=voltage_changes,reactive_PV_to_PQ_changes=candidate.conversions,
        candidate_point=candidate.point.metadata(),VSG_apparent_mva=vsg_power.tolist(),
        added_VSG_capacity_passed=bool(np.all(vsg_power<=30.+1e-6)),
        exclusions=['coupled_runtime_for_this_operating_point','native_dynamic_qualification',
            'physical_SG_apparent_capacity_verified','full_generator_capability_curves','paper_operating_point_reproduction'])
    write_json(output/'report.json',report);return report


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--output',type=Path,required=True)
    result=prepare(**vars(parser.parse_args()))
    print(json.dumps(dict(declared_initial_limits_passed=result['candidate_limit_audit']['declared_limits_passed'],
        VSG_capacity_passed=result['added_VSG_capacity_passed'],voltage_changes=result['voltage_setpoint_changes'],
        Q_changes=result['reactive_PV_to_PQ_changes']),indent=2))


if __name__=='__main__':main()
