"""在独立目录导出原版 IEEE39 的额外故障位置矩阵。"""

import argparse
import json
import re
from pathlib import Path
from unittest.mock import patch

from vsg_bench.envpool39 import ROOT
from openmodelica_vsg.marl import build_fault


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bus", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    topology = json.loads((ROOT / "openmodelica_vsg/data/extracted/topology.json").read_text())["electrical"]
    ports = topology["bus_measurements"][str(args.bus)]["phase_ports"]
    nets = [int(topology["port_net_index"][ports[str(phase)][0]].removeprefix("net_")) for phase in (1, 2, 3)]
    original = build_fault.make_wrapper

    def relocate_fault(fraction: int, period: str):
        source, ids = original(fraction, period)
        for phase, net in enumerate(nets, 1):
            source, count = re.subn(
                rf"connect\(node\[\d+\], fault_2725\.p\[{phase}\]\);[^\n]*",
                f"connect(node[{net}], fault_2725.p[{phase}]);",
                source,
            )
            if count != 1:
                raise ValueError(f"预期第 {phase} 相恰有一个短路触点连接")
        return source, ids

    args.output.mkdir(parents=True, exist_ok=False)
    with patch.object(build_fault, "make_wrapper", relocate_fault):
        build_fault.build(args.output)
    manifest_path = args.output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["fault_bus"] = args.bus
    manifest["fault_node_indices"] = [net - 1 for net in nets]
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
