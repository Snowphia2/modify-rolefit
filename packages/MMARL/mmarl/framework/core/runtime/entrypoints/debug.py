"""
BaseDebugEntrypoint: Debug 入口基类

设计原则：
- 单一职责：只负责调试流程
- 复用 checkpoint 解析：继承自 BaseEvalEntrypoint
- Handler 模式：通过 BaseDebugHandler 处理每步逻辑
"""

from typing import Any

import numpy as np
import torch

from mmarl.framework.core.runtime.entrypoints.eval import BaseEvalEntrypoint
from mmarl.framework.core.configs.configs import ExperimentConfig, CheckpointConfig
from mmarl.framework.core.runtime.plugins.optional.debug import (
    BaseDebugHandler,
    DebugStepContext,
    DebugEpisodeContext,
)
from common_logger import get_logger

logger = get_logger(__name__)


def _t2n(x: torch.Tensor) -> np.ndarray:
    """将 torch tensor 转换为 numpy array"""
    return x.detach().cpu().numpy()


class BaseDebugEntrypoint(BaseEvalEntrypoint):
    """
    Debug 入口基类
    
    职责：
    - 复用 checkpoint 解析逻辑（继承自 BaseEvalEntrypoint）
    - 构建 runner 并执行调试循环
    - 在每步调用 Handler 的钩子方法
    
    使用方式：
    ```python
    class DebugEntrypoint(BaseDebugEntrypoint):
        def __init__(self, experiment, checkpoint, handler):
            super().__init__(experiment, checkpoint, handler)
    ```
    """

    def __init__(
        self,
        experiment: ExperimentConfig,
        checkpoint: CheckpointConfig,
        handler: BaseDebugHandler,
    ):
        """
        初始化调试入口
        
        :param experiment: 实验配置对象
        :param checkpoint: Checkpoint 配置
        :param handler: 调试处理器实例
        """
        super().__init__(experiment, checkpoint)
        self._handler = handler

    def run(self, exp_name: str | None = None) -> None:
        """
        Debug 流程
        
        :param exp_name: 实验名称（None 时自动推断）
        """
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 1. 解析 checkpoint 路径（继承自父类）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        checkpoint_path = self._resolve_checkpoint()
        logger.info("✓ 加载 checkpoint: %s", checkpoint_path)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 2. 设置 results 目录
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        self._setup_results_dir()

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 3. 构造 runner（注入 checkpoint）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        resolved_exp_name = exp_name or self.get_default_exp_name()
        self._build_runner_with_checkpoint("debug", resolved_exp_name, checkpoint_path)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 4. 执行调试循环
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        self._debug_loop()

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 5. 清理资源
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        if self._runner is not None:
            if (
                hasattr(self._runner, "eval_envs")
                and self._runner.eval_envs is not None
            ):
                self._runner.eval_envs.close()
            self._runner.close()

    def _debug_loop(self) -> None:
        """
        调试主循环
        
        类似 render 模式的串行执行，但在每步调用 Handler 的钩子方法。
        """
        if self._runner is None:
            raise RuntimeError("Runner 未初始化")

        eval_envs = self._runner.eval_envs
        if eval_envs is None:
            raise RuntimeError("Eval 环境未初始化")

        # 获取配置
        eval_args = self._runner.algo_args.get("eval", {})
        n_episodes = eval_args.get("n_eval_episodes", 1)
        if n_episodes is None:
            n_episodes = 1

        # 判断是否需要手动扩展维度
        manual_expand_dims = getattr(self._runner, "manual_expand_dims", False)

        if manual_expand_dims:
            self._debug_loop_manual_expand_dims(eval_envs, n_episodes)
        else:
            self._debug_loop_normal(eval_envs, n_episodes)

    def _debug_loop_manual_expand_dims(
        self, eval_envs: Any, n_episodes: int
    ) -> None:
        """
        调试循环（需要手动扩展维度的情况）
        
        :param eval_envs: 评估环境
        :param n_episodes: Episode 数量
        """
        for episode_idx in range(n_episodes):
            # Episode 开始
            ep_ctx = DebugEpisodeContext(env=eval_envs, episode_idx=episode_idx)
            self._handler.on_episode_start(ep_ctx)

            # Reset 环境
            eval_obs, _, eval_available_actions = eval_envs.reset()
            eval_obs = np.expand_dims(np.array(eval_obs), axis=0)
            eval_available_actions = (
                np.expand_dims(np.array(eval_available_actions), axis=0)
                if eval_available_actions is not None
                else None
            )

            # 初始化 RNN 状态
            eval_rnn_states = np.zeros(
                (
                    self._runner.env_num,
                    self._runner.num_agents,
                    self._runner.recurrent_n,
                    self._runner.rnn_hidden_size,
                ),
                dtype=np.float32,
            )
            eval_masks = np.ones(
                (self._runner.env_num, self._runner.num_agents, 1), dtype=np.float32
            )

            step_idx = 0
            total_reward = 0.0

            while True:
                # 获取动作
                eval_actions_collector = []
                for agent_id in range(self._runner.num_agents):
                    eval_actions, temp_rnn_state = self._runner.actor[agent_id].act(
                        eval_obs[:, agent_id],
                        eval_rnn_states[:, agent_id],
                        eval_masks[:, agent_id],
                        eval_available_actions[:, agent_id]
                        if eval_available_actions is not None
                        else None,
                        deterministic=True,
                    )
                    eval_rnn_states[:, agent_id] = _t2n(temp_rnn_state)
                    eval_actions_collector.append(_t2n(eval_actions))

                eval_actions = np.array(eval_actions_collector).transpose(1, 0, 2)

                # 执行 step
                (
                    eval_obs,
                    _,
                    eval_rewards,
                    eval_dones,
                    eval_infos,
                    eval_available_actions,
                ) = eval_envs.step(eval_actions[0])

                total_reward += eval_rewards[0][0]

                # 扩展维度
                eval_obs = np.expand_dims(np.array(eval_obs), axis=0)
                eval_available_actions = (
                    np.expand_dims(np.array(eval_available_actions), axis=0)
                    if eval_available_actions is not None
                    else None
                )

                # 创建步骤上下文
                step_ctx = DebugStepContext(
                    env=eval_envs,
                    step_idx=step_idx,
                    episode_idx=episode_idx,
                    observations=eval_obs[0],  # 移除 batch 维度
                    rewards=eval_rewards,
                    dones=eval_dones,
                    actions=eval_actions[0],  # 移除 batch 维度
                    infos=eval_infos,
                )

                # 调用 Handler 钩子
                self._handler.on_step(step_ctx)

                # 检查停止条件
                if self._handler.should_stop() or eval_dones[0]:
                    break

                step_idx += 1

            # Episode 结束
            ep_ctx.total_reward = total_reward
            ep_ctx.total_steps = step_idx
            self._handler.on_episode_end(ep_ctx)

            # 检查全局停止条件
            if self._handler.should_stop():
                break

    def _debug_loop_normal(self, eval_envs: Any, n_episodes: int) -> None:
        """
        调试循环（正常情况，不需要手动扩展维度）
        
        :param eval_envs: 评估环境
        :param n_episodes: Episode 数量
        """
        for episode_idx in range(n_episodes):
            # Episode 开始
            ep_ctx = DebugEpisodeContext(env=eval_envs, episode_idx=episode_idx)
            self._handler.on_episode_start(ep_ctx)

            # Reset 环境
            eval_obs, _, eval_available_actions = eval_envs.reset()

            # 初始化 RNN 状态
            eval_rnn_states = np.zeros(
                (
                    self._runner.env_num,
                    self._runner.num_agents,
                    self._runner.recurrent_n,
                    self._runner.rnn_hidden_size,
                ),
                dtype=np.float32,
            )
            eval_masks = np.ones(
                (self._runner.env_num, self._runner.num_agents, 1), dtype=np.float32
            )

            step_idx = 0
            total_reward = 0.0

            while True:
                # 获取动作
                eval_actions_collector = []
                for agent_id in range(self._runner.num_agents):
                    eval_actions, temp_rnn_state = self._runner.actor[agent_id].act(
                        eval_obs[:, agent_id],
                        eval_rnn_states[:, agent_id],
                        eval_masks[:, agent_id],
                        eval_available_actions[:, agent_id]
                        if eval_available_actions is not None
                        else None,
                        deterministic=True,
                    )
                    eval_rnn_states[:, agent_id] = _t2n(temp_rnn_state)
                    eval_actions_collector.append(_t2n(eval_actions))

                eval_actions = np.array(eval_actions_collector).transpose(1, 0, 2)

                # 执行 step
                (
                    eval_obs,
                    _,
                    eval_rewards,
                    eval_dones,
                    eval_infos,
                    eval_available_actions,
                ) = eval_envs.step(eval_actions)

                total_reward += eval_rewards[0][0]

                # 创建步骤上下文
                step_ctx = DebugStepContext(
                    env=eval_envs,
                    step_idx=step_idx,
                    episode_idx=episode_idx,
                    observations=eval_obs,
                    rewards=eval_rewards,
                    dones=eval_dones,
                    actions=eval_actions,
                    infos=eval_infos,
                )

                # 调用 Handler 钩子
                self._handler.on_step(step_ctx)

                # 检查停止条件
                if self._handler.should_stop() or eval_dones[0]:
                    break

                step_idx += 1

            # Episode 结束
            ep_ctx.total_reward = total_reward
            ep_ctx.total_steps = step_idx
            self._handler.on_episode_end(ep_ctx)

            # 检查全局停止条件
            if self._handler.should_stop():
                break
