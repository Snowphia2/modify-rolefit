"""用于分散执行的轻量级世界模型。

该模块只描述世界模型本身，不改变 HARL runner 或现有 actor 的输入维度。
训练时可以使用环境提供的全局状态作为 teacher，执行时模型只接收某个
agent 的局部观测和动作，输出其他 agent 的状态估计。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class WorldModelConfig:
    """世界模型的网络配置。"""

    local_obs_dim: int
    action_dim: int
    remote_state_dim: int
    hidden_dim: int = 256
    num_layers: int = 2


class RemoteStateWorldModel(nn.Module):
    """从单个 agent 的局部转移预测远端状态。

    输入是 ``[local_obs, action]``，输出是下一时刻的远端状态向量。
    在 MultiWalker 中，``remote_state`` 可以定义为其它 walker 的观测拼接；
    在 MAPDN/SUMO 中，也可以定义为其它节点的局部摘要。
    """

    def __init__(self, config: WorldModelConfig) -> None:
        super().__init__()
        if config.num_layers < 1:
            raise ValueError("num_layers 必须大于等于 1")
        if min(
            config.local_obs_dim,
            config.action_dim,
            config.remote_state_dim,
            config.hidden_dim,
        ) <= 0:
            raise ValueError("世界模型的维度必须为正数")

        layers: list[nn.Module] = []
        input_dim = config.local_obs_dim + config.action_dim
        for layer_idx in range(config.num_layers):
            layers.extend(
                [
                    nn.Linear(input_dim if layer_idx == 0 else config.hidden_dim, config.hidden_dim),
                    nn.LayerNorm(config.hidden_dim),
                    nn.SiLU(),
                ]
            )
        layers.append(nn.Linear(config.hidden_dim, config.remote_state_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, local_obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """预测下一时刻的远端状态。"""
        if local_obs.shape[:-1] != action.shape[:-1]:
            raise ValueError("local_obs 和 action 的 batch 维度必须一致")
        features = torch.cat((local_obs, action), dim=-1)
        return self.network(features)

    def loss(
        self,
        local_obs: torch.Tensor,
        action: torch.Tensor,
        target_remote_state: torch.Tensor,
    ) -> torch.Tensor:
        """计算平滑 L1 预测损失。"""
        prediction = self(local_obs, action)
        if prediction.shape != target_remote_state.shape:
            raise ValueError(
                "target_remote_state 形状不匹配: "
                f"prediction={tuple(prediction.shape)}, "
                f"target={tuple(target_remote_state.shape)}"
            )
        return nn.functional.smooth_l1_loss(prediction, target_remote_state)


def make_remote_state_target(
    all_agent_obs: torch.Tensor,
    agent_id: int,
) -> torch.Tensor:
    """从 ``[batch, n_agents, obs_dim]`` 提取某 agent 的远端观测目标。

    该函数只负责拼接观测，不包含环境特定语义；它适用于同构 agent。
    """
    if all_agent_obs.ndim != 3:
        raise ValueError("all_agent_obs 必须是 [batch, n_agents, obs_dim]")
    if not 0 <= agent_id < all_agent_obs.shape[1]:
        raise IndexError(f"agent_id 超出范围: {agent_id}")
    remote = torch.cat(
        [all_agent_obs[:, idx] for idx in range(all_agent_obs.shape[1]) if idx != agent_id],
        dim=-1,
    )
    return remote


__all__ = [
    "RemoteStateWorldModel",
    "WorldModelConfig",
    "make_remote_state_target",
]
