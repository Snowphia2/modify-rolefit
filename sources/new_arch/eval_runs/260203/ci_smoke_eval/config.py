"""CI 冒烟评估入口（DummyRunner）"""

from dataclasses import dataclass, field
from pathlib import Path

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core.configs.algo_id import AlgoId
from mmarl.framework.core.configs.configs import CheckpointConfig
from mmarl_custom.customized_envs.ci_smoke import CiSmokeEnv
from mmarl_custom.customized_envs.ci_smoke.exp_config import CiSmokeConfig


# ════════════════════════════════════════════════════════
# Dummy Runner（避免真实环境依赖）
# ════════════════════════════════════════════════════════


class DummyRunner:
    """最小 Runner，仅用于流程验证"""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.eval_envs = None

    def run(self):
        return None

    def eval(self):
        return None

    def eval_once(self, step: int | None = None):
        return None

    def eval_every_thread_sync(self, step: int | None = None):
        return None

    def render(self, mode: str):
        return ([], [], {})

    def close(self):
        return None


# 强制使用 DummyRunner
AlgoId.MAPPO._runner_cls = DummyRunner  # type: ignore[attr-defined]


DUMMY_CKPT_DIR = Path(__file__).resolve().parent / "dummy_checkpoint"


@dataclass
class RunConfig(CiSmokeConfig):
    """评估模式"""

    mode = RunMode.EVAL
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(path=str(DUMMY_CKPT_DIR))
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    CiSmokeEnv.run(cfg)


if __name__ == "__main__":
    main()
