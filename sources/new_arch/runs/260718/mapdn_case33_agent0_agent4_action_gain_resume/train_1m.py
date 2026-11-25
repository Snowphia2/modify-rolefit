"""
MAPDN case33 agent0+4 动作放大 + load rise 场景：从 load_rise 大模型继续训 1M 步。
"""

from dataclasses import dataclass, field
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core.configs.configs import TrainConfig, WandbConfig
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl_custom.customized_envs.mapdn_transient_curriculum import (
    MapdnTransientCurriculumEnv,
)


def _load_common_symbols() -> tuple[type[Any], type[Any]]:
    common_path = Path(__file__).with_name('common.py')
    spec = spec_from_file_location(
        'mapdn_case33_agent0_agent4_action_gain_resume_common',
        common_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f'无法加载 common.py: {common_path}')

    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    base_resume_run_config = getattr(module, 'BaseResumeRunConfig')
    resume_train_algo_config = getattr(module, 'ResumeTrainAlgoConfig')
    return base_resume_run_config, resume_train_algo_config


BaseResumeRunConfig, ResumeTrainAlgoConfig = _load_common_symbols()


@dataclass
class Train1mAlgoConfig(ResumeTrainAlgoConfig):
    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            num_env_steps=1_000_000,
            n_rollout_threads=20,
            episode_length=240,
        )
    )


@dataclass
class RunConfig(BaseResumeRunConfig):
    mode: RunMode = RunMode.TRAIN
    train_algo_cfg: Train1mAlgoConfig = field(default_factory=Train1mAlgoConfig)
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=False,
            project='mmarl-mapdn',
            group='case33-agent0-agent4-action-gain-resume-1m',
            tags=['mapdn', 'case33', 'action_gain', 'agent0', 'agent4', 'resume', '1m'],
            sync_tensorboard=False,
        )
    )


cs = ConfigStore.instance()
cs.store(name='config', node=RunConfig)


@hydra.main(version_base=None, config_name='config')
def main(cfg: RunConfig) -> None:
    MapdnTransientCurriculumEnv.run(cfg)


if __name__ == '__main__':
    main()
