import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor/envpool"))
import argparse

import envpool
from envpool.openmodelica.openmodelica_envpool import PlantProbe
from fmpy import read_model_description
from fmpy.fmi2 import FMU2Slave

p = argparse.ArgumentParser()
p.add_argument("--threads", type=int, default=1)
p.add_argument("--raw", action="store_true")
args = p.parse_args()
desc = read_model_description(ROOT / "artifacts/fmu39", validate=False)
vr = {v.name: v.valueReference for v in desc.modelVariables}
f = FMU2Slave(
    guid=desc.guid,
    unzipDirectory=str(ROOT / "artifacts/fmu39"),
    modelIdentifier=desc.coSimulation.modelIdentifier,
    instanceName="oracle",
)
f.instantiate()
f.setupExperiment(startTime=0, tolerance=0.01)
f.setReal([vr["fraction"], vr["stepTime"]], [0.2, 0.05])
f.enterInitializationMode()
f.setReal(
    [vr[f"{k}[{j}]"] for k in ("M_cmd", "D_cmd") for j in range(1, 11)],
    list(np.r_[np.full(10, 0.02), np.full(10, 0.2)]),
)
f.exitInitializationMode()
if args.raw:
    native = PlantProbe(
        str(ROOT / "artifacts/fmu39.bin"),
        0.0001,
        0.01,
        0.05,
        0.7,
        0.2,
        str(ROOT / "artifacts/fmu39"),
    )
else:
    native = envpool.make_gymnasium(
        "VSG39FMU-v0",
        num_envs=1,
        num_threads=args.threads,
        horizon_s=2,
        fault_on=0.05,
        fractions=[0.2],
        max_frequency_deviation_hz=1e6,
        max_angle_excursion_rad=1e6,
        max_spread_hz=1e6,
        min_voltage_ratio=0.0,
    )
    native.reset()
for key, size in [("omega", 10), ("theta", 10), ("P", 10), ("busRms", 39)]:
    f.getReal([vr[f"{key}[{j}]"] for j in range(1, size + 1)])
command = np.zeros((1, 10, 2))
rng = np.random.default_rng(97)
time = 0
for step in range(12):
    actions = rng.uniform(-0.5, 0.5, (1, 10, 2))
    command += 0.2 * (actions - command)
    m = 0.02 * 4 ** command[0, :, 0]
    d = 0.2 * 4 ** command[0, :, 1]
    f.setReal(
        [vr[f"{k}[{j}]"] for k in ("M_cmd", "D_cmd") for j in range(1, 11)], list(np.r_[m, d])
    )
    for _ in range(100):
        f.doStep(currentCommunicationPoint=time, communicationStepSize=0.0001)
        time += 0.0001
    if args.raw:
        info = native.step(m.tolist(), d.tolist())
        frequency = np.array(info["frequency"])
        input_error = 0
    else:
        *_, info = native.step(actions)
        frequency = info["frequency"][0]
        input_error = float(max(np.max(np.abs(info["M"][0] - m)), np.max(np.abs(info["D"][0] - d))))
    expected = np.array(f.getReal([vr[f"omega[{j}]"] for j in range(1, 11)])) / (2 * np.pi)
    for key, size in [("theta", 10), ("P", 10), ("busRms", 39)]:
        f.getReal([vr[f"{key}[{j}]"] for j in range(1, size + 1)])
    print(
        json.dumps(
            dict(
                step=step,
                input_error=input_error,
                frequency_error=float(np.max(np.abs(frequency - expected))),
            )
        ),
        flush=True,
    )
f.freeInstance()
