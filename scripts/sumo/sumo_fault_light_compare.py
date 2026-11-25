"""SUMO 轻中度故障场景 compare 脚本。"""

from __future__ import annotations

import importlib
from typing import Protocol, cast


class _MainModule(Protocol):
    def main(self) -> None: ...


def main() -> None:
    module = cast(
        _MainModule,
        importlib.import_module(
            "sources.new_arch.eval_runs.260716.sumo_fault_light_compare.eval"
        ),
    )
    module.main()


if __name__ == "__main__":
    main()
