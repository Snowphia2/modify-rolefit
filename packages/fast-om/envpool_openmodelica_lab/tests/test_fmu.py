"""FMPy 与 C++ 调用同一冻结 FMU，检查接口、动作和并行状态隔离。"""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vendor/envpool"), str(ROOT / "oracle")]
import envpool
from fmpy import read_model_description
from fmpy.fmi2 import FMU2Slave


def test_fmu_against_fmpy_and_parallel():
    desc = read_model_description(ROOT / "artifacts/fmu39", validate=False)
    variables = {v.name: v.valueReference for v in desc.modelVariables}
    cpp = envpool.make_gymnasium(
        "VSG39FMU-v0",
        num_envs=2,
        num_threads=2,
        horizon_s=0.2,
        fault_on=0.05,
        fractions=[0.2, 0.3],
        max_frequency_deviation_hz=1e6,
        max_angle_excursion_rad=1e6,
        max_spread_hz=1e6,
        min_voltage_ratio=0.0,
    )
    refs = []
    try:
        for i, fraction in enumerate((0.2, 0.3)):
            f = FMU2Slave(
                guid=desc.guid,
                unzipDirectory=str(ROOT / "artifacts/fmu39"),
                modelIdentifier=desc.coSimulation.modelIdentifier,
                instanceName=f"fmpy_{i}",
            )
            f.instantiate()
            f.setupExperiment(startTime=0, tolerance=0.01)
            f.setReal([variables["fraction"], variables["stepTime"]], [fraction, 0.05])
            f.enterInitializationMode()
            f.setReal(
                [variables[f"{key}[{j}]"] for key in ("M_cmd", "D_cmd") for j in range(1, 11)],
                list(np.r_[np.full(10, 0.02), np.full(10, 0.2)]),
            )
            f.exitInitializationMode()
            refs.append(f)
        obs, info = cpp.reset()
        command = np.zeros((2, 10, 2))
        rng = np.random.default_rng(97)
        times = np.zeros(2)
        max_errors = {}
        for step in range(12):
            actions = rng.uniform(-0.5, 0.5, (2, 10, 2))
            command += 0.2 * (actions - command)
            for i, f in enumerate(refs):
                m = np.array([0.02 * math.pow(4.0, x) for x in command[i, :, 0]])
                d = np.array([0.2 * math.pow(4.0, x) for x in command[i, :, 1]])
                f.setReal(
                    [variables[f"{key}[{j}]"] for key in ("M_cmd", "D_cmd") for j in range(1, 11)],
                    list(np.r_[m, d]),
                )
                for _ in range(100):
                    f.doStep(currentCommunicationPoint=times[i], communicationStepSize=0.0001)
                    times[i] += 0.0001
            observed, reward, term, trunc, info = cpp.step(actions)
            assert not info["solver_error"].any()
            assert not info["invalid_transition"].any()
            np.testing.assert_allclose(
                info["delta_omega"], (info["frequency"] - 60.0) * (2 * np.pi), rtol=0, atol=1e-13
            )
            for key, size, name in [
                ("omega", 10, "frequency"),
                ("theta", 10, "theta"),
                ("P", 10, "power"),
                ("busRms", 39, "voltage"),
            ]:
                expected = np.array(
                    [
                        f.getReal([variables[f"{key}[{j}]"] for j in range(1, size + 1)])
                        for f in refs
                    ]
                )
                if key == "omega":
                    expected /= 2 * np.pi
                max_errors[name] = max(
                    max_errors.get(name, 0), float(np.max(np.abs(info[name] - expected)))
                )
                np.testing.assert_allclose(
                    info[name],
                    expected,
                    rtol=1e-12,
                    atol={"frequency": 1e-10, "theta": 1e-10, "power": 1e-3, "voltage": 1e-6}[name],
                )
            # FMU 和矩阵后端的启动工况不同，阈值放宽仅用于保持本接口对拍回合。
            if term.any() or trunc.any():
                break
        import json

        (ROOT / "reports/fmu_errors.json").write_text(
            json.dumps({"steps": step + 1, "max_absolute_errors": max_errors}, indent=2) + "\n"
        )
    finally:
        for f in refs:
            f.freeInstance()
        cpp.close()
