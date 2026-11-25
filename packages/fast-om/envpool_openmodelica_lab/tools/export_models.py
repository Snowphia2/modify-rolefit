"""冻结参照模型，并导出 C++ 初始化使用的数组；不参与运行期步进。"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "oracle"))


def archive(path: Path, arrays: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(b"VSGARR01")
        stream.write(struct.pack("<Q", len(arrays)))
        for name, value in arrays.items():
            a = np.asarray(value)
            if np.iscomplexobj(a):
                a = np.stack([a.real, a.imag], axis=-1)
            a = np.ascontiguousarray(a, dtype="<f8")
            encoded = name.encode()
            stream.write(struct.pack("<QQ", len(encoded), a.ndim))
            stream.write(encoded)
            stream.write(struct.pack("<" + "Q" * a.ndim, *a.shape))
            stream.write(a.tobytes())


def dense_arrays(net, prefix, result):
    for name in (
        "f",
        "g_start",
        "g_end",
        "bias",
        "x0",
        "u0",
        "y0",
        "c",
        "d",
        "current_index",
        "source_voltage_index",
        "node_voltage_index",
    ):
        result[prefix + name] = getattr(net, name)
    if net.method == "harmonic_foh":
        for name in ("g_start_cos", "g_end_cos"):
            result[prefix + name] = getattr(net, name)


def export_dense(args):
    from openmodelica_vsg.marl.fault_plant import FaultPlant
    from openmodelica_vsg.marl.plant import LinearPlant

    base = ROOT / "oracle/openmodelica_vsg/build"
    for h in args.steps:
        plant = FaultPlant(1, h=h, matrices_dir=base / "marl_fault")
        arrays = dict(
            kind=[1],
            ng=[10],
            nb=[39],
            nx=[plant.state_dim],
            h=[h],
            dt=[0.01],
            pset=plant.pset_w,
            baseline_M=plant.baseline_M,
            baseline_D=plant.baseline_D,
        )
        for (mask, step), network in plant.networks.items():
            prefix = f"n{mask}_{round(step * 1e10)}_"
            dense_arrays(network, prefix, arrays)
            arrays[prefix + "fault_index"] = [
                network.output_names.index(f"nodeVoltage[{k}]") for k in (100, 101, 102)
            ]
        archive(ROOT / f"artifacts/fault39_h{h:g}.bin", arrays)
    for method in args.methods:
        for h in args.steps:
            arrays = dict(
                kind=[0],
                ng=[10],
                nb=[39],
                h=[h],
                dt=[0.01],
                warmup=[args.warmup],
                fraction=[3],
                baseline_M=np.full(10, 0.02),
                baseline_D=np.full(10, 0.2),
            )
            # 参照端的快照写入 artifacts，避免改变冻结副本。
            plant = LinearPlant(
                3,
                [3, 4, 5],
                base / "marl_linear",
                h=h,
                method=method,
                warmup_seconds=args.warmup,
                snapshot_dir=ROOT / "artifacts/snapshots",
            )
            arrays["nx"] = [plant.state_dim]
            arrays["pset"] = plant.pset_w
            arrays["method"] = [("harmonic_foh", "foh", "tustin").index(method)]
            for (fraction, period), network in plant.networks.items():
                dense_arrays(network, f"f{fraction}_{period}_", arrays)
            for i, fraction in enumerate((3, 4, 5)):
                arrays[f"init{fraction}_x"] = plant.x[i]
                arrays[f"init{fraction}_theta"] = plant.theta[i]
                arrays[f"init{fraction}_omega"] = plant.delta_omega[i]
            archive(
                ROOT
                / (
                    f"artifacts/load39_{method}_h{h:g}"
                    + (f"_warmup{args.warmup:g}" if args.warmup else "")
                    + ".bin"
                ),
                arrays,
            )


def sparse_arrays(matrix, prefix, arrays):
    m = matrix.tocsc()
    arrays[prefix + "shape"] = m.shape
    arrays[prefix + "data"] = m.data
    arrays[prefix + "indices"] = m.indices
    arrays[prefix + "indptr"] = m.indptr


def export_sparse(args):
    import itertools

    from openmodelica_vsg.ieee118.network import OMEGA, Circuit
    from scipy.sparse import diags

    for buses in args.fault_buses:
        c = Circuit(tuple(buses))
        arrays = dict(
            kind=[2],
            ng=[c.ng],
            nb=[118],
            nx=[c.nx],
            e=c.e,
            initial=c.initial,
            emf=c.emf,
            gen_buses=c.gen_buses,
            gen_index=c.gen_index,
            fault_buses=buses,
            pset=c.pset_w,
            baseline_M=c.baseline_M,
            baseline_D=c.baseline_D,
        )
        sparse_arrays(c.b, "b_", arrays)
        # 保存各接点状态的矩阵；分解与任意步长缓存均由 C++ SuperLU 完成。
        for masks in itertools.product(range(8), repeat=len(buses)):
            key = sum(mask * (8**i) for i, mask in enumerate(masks))
            sparse_arrays(
                c.matrix(masks).astype(complex) - 1j * OMEGA * diags(c.e), f"k{key}_", arrays
            )
        archive(ROOT / ("artifacts/fault118_" + "_".join(map(str, buses)) + ".bin"), arrays)


def export_fmu():
    source = ROOT / "oracle/openmodelica_vsg/build/marl_fmu/MARLEnv.fmu"
    target = ROOT / "artifacts/fmu39"
    with zipfile.ZipFile(source) as z:
        z.extractall(target)
        desc = ET.fromstring(z.read("modelDescription.xml"))
    variables = {
        v.attrib["name"]: int(v.attrib["valueReference"]) for v in desc.find("ModelVariables")
    }
    names = {
        key: [f"{key}[{i}]" for i in range(1, size + 1)]
        for key, size in [
            ("M_cmd", 10),
            ("D_cmd", 10),
            ("omega", 10),
            ("theta", 10),
            ("P", 10),
            ("busRms", 39),
        ]
    }
    archive(
        ROOT / "artifacts/fmu39.bin",
        dict(
            kind=[3],
            ng=[10],
            nb=[39],
            nx=[0],
            fraction=[variables["fraction"]],
            stepTime=[variables["stepTime"]],
            **{key: np.array([variables[n] for n in values]) for key, values in names.items()},
        ),
    )
    (target / "interface.json").write_text(
        json.dumps(
            dict(
                guid=desc.attrib["guid"],
                co_simulation=desc.find("CoSimulation").attrib,
                names=names,
            ),
            indent=2,
        )
        + "\n"
    )
    (target / "guid.txt").write_text(desc.attrib["guid"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=float, nargs="+", default=[0.001, 0.0001])
    parser.add_argument("--methods", nargs="+", default=["harmonic_foh", "foh", "tustin"])
    parser.add_argument("--warmup", type=float, default=0.0)
    parser.add_argument("--fault-buses", nargs="+", default=["69", "69,89"])
    args = parser.parse_args()
    args.fault_buses = [tuple(map(int, x.split(","))) for x in args.fault_buses]
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        export_dense(args)
        export_sparse(args)
        export_fmu()
    hashes = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (ROOT / "artifacts").glob("*.bin")
    }
    (ROOT / "artifacts/model_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print(json.dumps({"导出模型": list(hashes)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
