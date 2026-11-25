"""Ingolstadt7 异构路口的 CTDE 实验。"""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle

from .exp_config import IngolstadtConfig
from .dtde_config import IngolstadtDTDEConfig


class IngolstadtEnv(BaseCustomizedEnv):
    default_config_cls = IngolstadtConfig
    snapshot_modules = ('mmarl_custom', 'mmarl', 'harl', 'sumo_rl')

    @classmethod
    def get_snapshot_files(cls, cfg) -> tuple[Path, ...]:
        files = [Path(path) for path in (cfg.env_cfg.net_file, cfg.env_cfg.route_file,
                                        cfg.eval_env_cfg.net_file, cfg.eval_env_cfg.route_file)]
        lockfile = Path(__file__).resolve().parents[5] / 'uv.lock'
        if lockfile.is_file():
            files.append(lockfile)
        return tuple(files)

    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .entrypoint import EvalEntrypoint, RenderEntrypoint, TrainEntrypoint

        return EntrypointBundle(train=TrainEntrypoint, eval=EvalEntrypoint, render=RenderEntrypoint)

    @classmethod
    def _infer_directories(cls) -> tuple[Path, Path]:
        day = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%y%m%d')
        root = Path.cwd() / 'outputs-2609' / day / 'ingolstadt7_mappo'
        return root, root / 'logs'

    @classmethod
    def _infer_mnemonic(cls) -> str:
        return 'ingolstadt7_mappo'


class IngolstadtDTDEEnv(IngolstadtEnv):
    default_config_cls = IngolstadtDTDEConfig

    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .dtde_entrypoint import DTDEEvalEntrypoint, DTDERenderEntrypoint, DTDETrainEntrypoint

        return EntrypointBundle(train=DTDETrainEntrypoint, eval=DTDEEvalEntrypoint, render=DTDERenderEntrypoint)

    @classmethod
    def _infer_directories(cls) -> tuple[Path, Path]:
        day = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%y%m%d')
        root = Path.cwd() / 'outputs-2609' / day / 'ingolstadt7_ippo_dtde'
        return root, root / 'logs'

    @classmethod
    def _infer_mnemonic(cls) -> str:
        return 'ingolstadt7_ippo_dtde'
