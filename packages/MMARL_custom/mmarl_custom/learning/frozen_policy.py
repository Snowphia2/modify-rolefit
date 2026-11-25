"""冻结策略适配器：只加载actor与前向推理，不创建优化器。"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from harl.models.policy_models.stochastic_policy import StochasticPolicy


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class PolicySpec:
    checkpoint: Path | None
    config_file: Path | None

    @classmethod
    def from_checkpoint(cls, checkpoint: Path) -> 'PolicySpec':
        checkpoint = checkpoint.resolve()
        result = checkpoint.parent.parent if checkpoint.name == 'latest' else checkpoint.parent
        config_file = result / 'config.json'
        if not checkpoint.is_dir() or not config_file.is_file():
            raise ValueError('Checkpoint requires a model directory and training config.json')
        return cls(checkpoint, config_file)

    def config(self) -> dict[str, Any]:
        return json.loads(self.config_file.read_text()) if self.config_file is not None else {}


class Policy(Protocol):
    def act(self, observations: list[np.ndarray], available: list[np.ndarray]) -> np.ndarray: ...


class FrozenPolicy:
    def __init__(self, spec: PolicySpec, observation_spaces: list, action_spaces: list):
        if spec.checkpoint is None:
            raise ValueError('FrozenPolicy requires checkpoint weights')
        config = spec.config()
        args = {**config['algo_args']['model'], **config['algo_args']['algo']}
        self.shared = config['algo_args']['algo']['share_param']
        self.actors = []
        self.hashes: dict[str, str] = {}
        count = len(observation_spaces)
        for index in range(1 if self.shared else count):
            path = spec.checkpoint / f'actor_agent{index}.pt'
            self.hashes[str(path)] = file_hash(path)
            actor = StochasticPolicy(args, observation_spaces[index], action_spaces[index])
            actor.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            actor.eval()
            actor.requires_grad_(False)
            self.actors.append(actor)
        self.hidden = np.zeros((count, args['recurrent_n'], args['hidden_sizes'][-1]), dtype=np.float32)
        self.masks = np.ones((count, 1), dtype=np.float32)

    @torch.no_grad()
    def act(self, observations: list[np.ndarray], available: list[np.ndarray]) -> np.ndarray:
        if self.shared:
            value, _, state = self.actors[0](np.asarray(observations), self.hidden, self.masks,
                                            np.asarray(available), deterministic=True)
            self.hidden = state.cpu().numpy()
            return value.cpu().numpy().reshape(-1)
        selected = []
        for index, actor in enumerate(self.actors):
            value, _, state = actor(np.asarray(observations[index])[None], self.hidden[index:index+1],
                                   self.masks[index:index+1], np.asarray(available[index])[None], deterministic=True)
            selected.append(int(value.item()))
            self.hidden[index:index+1] = state.cpu().numpy()
        return np.asarray(selected)

    def verify_checkpoint(self) -> None:
        if not all(file_hash(Path(path)) == digest for path, digest in self.hashes.items()):
            raise RuntimeError('Checkpoint files changed during frozen evaluation')


class FixedSignalPolicy:
    """固定配时由环境执行，传入占位动作。"""

    def act(self, observations: list[np.ndarray], available: list[np.ndarray]) -> np.ndarray:
        return np.zeros(len(observations), dtype=np.int64)
