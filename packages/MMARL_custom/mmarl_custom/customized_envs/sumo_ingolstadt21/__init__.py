"""Ingolstadt21：复用异构接口和MAPPO/IPPO，隔离实验输出。"""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from mmarl_custom.customized_envs.sumo_ingolstadt import IngolstadtEnv, IngolstadtDTDEEnv

from .exp_config import Ingolstadt21Config, Ingolstadt21DTDEConfig


class Ingolstadt21OutputMixin:
    experiment_name = 'ingolstadt21_mappo'

    @classmethod
    def _infer_directories(cls) -> tuple[Path, Path]:
        day = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%y%m%d')
        root = Path.cwd() / 'outputs-2609' / day / cls.experiment_name
        return root, root / 'logs'

    @classmethod
    def _infer_mnemonic(cls) -> str:
        return cls.experiment_name


class Ingolstadt21Env(Ingolstadt21OutputMixin, IngolstadtEnv):
    default_config_cls = Ingolstadt21Config


class Ingolstadt21DTDEEnv(Ingolstadt21OutputMixin, IngolstadtDTDEEnv):
    default_config_cls = Ingolstadt21DTDEConfig
    experiment_name = 'ingolstadt21_ippo_dtde'
