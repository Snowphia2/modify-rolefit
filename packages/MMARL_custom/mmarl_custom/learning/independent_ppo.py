"""复用采样调度，每个路口独立计算回报、优势和梯度。"""

from typing import Any, cast

import numpy as np
import torch
from harl.algorithms.critics.v_critic import VCritic
from harl.common.buffers.on_policy_critic_buffer_ep import OnPolicyCriticBufferEP
from harl.common.valuenorm import ValueNorm
from harl.runners.on_policy_ma_runner import OnPolicyMARunner
from mmarl.framework.core.runtime.on_policy_base_runner import OnPolicyBaseRunner


class IndependentCritics:
    """FP 批次按 agent 拆分；各自持有优化器和价值归一化统计。"""

    def __init__(self, args: dict, space: Any, num_agents: int, device: torch.device):
        self.members = [VCritic(args, space, device) for _ in range(num_agents)]
        self.buffers = [OnPolicyCriticBufferEP(args, space) for _ in range(num_agents)]
        self.normalizers = [ValueNorm(1, device=device) if args['use_valuenorm'] else None
                            for _ in range(num_agents)]
        # 现有 save/restore 通过 .critic 保存全部网络及各自的统计量。
        self.critic = torch.nn.ModuleDict({
            'networks': torch.nn.ModuleList([member.critic for member in self.members]),
            'normalizers': torch.nn.ModuleList([n for n in self.normalizers if n is not None]),
        })

    def get_values(self, obs: np.ndarray, states: np.ndarray, masks: np.ndarray) -> tuple:
        count = len(self.members)
        results = [member.get_values(obs[i::count], states[i::count], masks[i::count])
                   for i, member in enumerate(self.members)]
        values = torch.stack([r[0] for r in results], dim=1).flatten(0, 1)
        hidden = torch.stack([r[1] for r in results], dim=1).flatten(0, 1)
        return values, hidden

    @torch.no_grad()
    def compute_returns(self, buffer: Any) -> None:
        for i, (member, local, norm) in enumerate(zip(
            self.members, self.buffers, self.normalizers, strict=True,
        )):
            for key in ('share_obs', 'rnn_states_critic', 'value_preds', 'returns',
                        'rewards', 'masks', 'bad_masks'):
                getattr(local, key)[:] = getattr(buffer, key)[:, :, i]
            value, _ = member.get_values(local.share_obs[-1], local.rnn_states_critic[-1], local.masks[-1])
            local.compute_returns(value.cpu().numpy(), norm)
            buffer.returns[:, :, i] = local.returns

    def train(self, buffer: Any, value_normalizer: Any = None) -> dict:
        results = [member.train(local, norm) for member, local, norm in zip(
            self.members, self.buffers, self.normalizers, strict=True,
        )]
        return {key: sum(result[key] for result in results) / len(results) for key in results[0]}

    def prep_rollout(self) -> None:
        self.critic.eval()

    def prep_training(self) -> None:
        self.critic.train()

    def lr_decay(self, episode: int, episodes: int) -> None:
        for member in self.members:
            member.lr_decay(episode, episodes)


class OnPolicyIndependentRunner(OnPolicyMARunner):
    @torch.no_grad()
    def compute(self) -> None:
        cast(IndependentCritics, self.critic).compute_returns(self.critic_buffer)

    def train(self) -> tuple:
        actor_infos = []
        critics = cast(IndependentCritics, self.critic)
        for actor, buffer, local, norm in zip(
            self.actor, self.actor_buffer, critics.buffers, critics.normalizers, strict=True,
        ):
            values = local.value_preds[:-1]
            if norm is not None:
                values = norm.denormalize(values)
            # EP 仅用于单个 agent 的优势归一化，避免 FP 的跨 agent 统计。
            actor_infos.append(actor.train(buffer, local.returns[:-1] - values, 'EP'))
        return actor_infos, self.critic.train(self.critic_buffer)


class DTDEPolicyRunner(OnPolicyBaseRunner):
    def create_critic(self, observation_space: Any) -> IndependentCritics:
        runner = self.harl_runner
        if runner.share_param or runner.state_type != 'FP':
            raise ValueError('DTDE requires independent actors and local FP observations')
        return IndependentCritics(
            {**runner.algo_args['train'], **runner.algo_args['model'], **runner.algo_args['algo']},
            observation_space, runner.num_agents, runner.device,
        )

    def create_value_normalizer(self) -> None:
        # 每个独立 critic 持有自己的归一化器，保持既有checkpoint格式。
        return None
