"""
BaseDebugSession：脚本化调试会话基类

提供简洁的调试接口，支持：
- 指定 rank 运行
- 单环境单 episode
- 逐步执行和数据提取
- TensorBoard 记录（标量 + 图片）
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv
    from mmarl.framework.core.configs.hydra_config import HydraRunConfig
    from mmarl.framework.core.env.interface_base import MMARLEnvInterfaceBase

from common_logger import get_logger

logger = get_logger(__name__)


def _t2n(x: torch.Tensor) -> np.ndarray:
    """将 torch tensor 转换为 numpy array"""
    return x.detach().cpu().numpy()


class BaseDebugSession(ABC):
    """
    调试会话基类 - 抽象设计，可复用到不同环境

    提供：
    1. 环境创建和模型加载
    2. 逐步执行接口（reset/step/get_action）
    3. TensorBoard 记录（标量 + 图片）
    4. 数据提取接口（由子类实现）
    """

    def __init__(
        self,
        env: "MMARLEnvInterfaceBase",
        runner: Any,
        tensorboard_dir: str | None = None,
    ):
        """
        初始化调试会话

        :param env: 环境实例（已设置好 rank）
        :param runner: HARL Runner 实例（已加载模型）
        :param tensorboard_dir: TensorBoard 日志目录（None 则不记录）
        """
        self.env = env
        self._runner = runner
        self._step_idx = 0
        self._episode_idx = 0

        # 初始化 TensorBoard writer
        if tensorboard_dir:
            from torch.utils.tensorboard import SummaryWriter

            self._writer = SummaryWriter(tensorboard_dir)
            logger.info("✓ TensorBoard 日志目录: %s", tensorboard_dir)
        else:
            self._writer = None

        # RNN 状态（用于支持 RNN 策略）
        self._rnn_states: np.ndarray | None = None
        self._masks: np.ndarray | None = None

    @classmethod
    def create(
        cls,
        customized_env_cls: type["BaseCustomizedEnv"] | None,
        config: "HydraRunConfig | Any",  # ExperimentConfig 在运行时导入
        checkpoint_path: str,
        rank: int = 0,
        tensorboard_dir: str | None = None,
        run_dir: "Path | str | None" = None,  # ✨ 新增：框架标准路径（避免 HARL 使用默认相对路径）
    ) -> "BaseDebugSession":
        """
        工厂方法：创建调试会话

        根据环境类型自动选择对应的 Session 类。

        :param customized_env_cls: CustomizedEnv 类（可选，如果 config 是 ExperimentConfig 则不需要）
        :param config: Hydra 配置对象或 ExperimentConfig
        :param checkpoint_path: Checkpoint 路径
        :param rank: 环境 rank（用于参数扫描）
        :param tensorboard_dir: TensorBoard 日志目录
        :return: DebugSession 实例（环境特定的子类）
        """
        from mmarl.framework.core.configs.configs import ExperimentConfig
        from mmarl.framework.core.runtime.entrypoints.base import BaseEntrypoint

        # 1. 转换配置（如果已经是 ExperimentConfig，直接使用）
        if isinstance(config, ExperimentConfig):
            experiment = config
        else:
            experiment = config.to_experiment()  # type: ignore

        # 2. 根据环境类型选择 Session 类
        from mmarl.framework.core.configs.env_id import EnvId

        env_id = experiment.env_id

        # 选择环境特定的 Session 类
        if env_id == EnvId.PETTINGZOO_MW:
            from mmarl.framework.envs.multiwalker.mmarl.debug.mw_debug_session import (
                MultiWalkerDebugSession,
            )

            session_cls = MultiWalkerDebugSession
        else:
            # 默认使用基类
            session_cls = cls

        # 3. 创建临时 Entrypoint 用于获取 HARL 配置
        class TempEntrypoint(BaseEntrypoint):
            pass

        temp_entrypoint = TempEntrypoint(experiment)
        
        # ✨ 3.5. 如果提供了 run_dir，从中提取路径信息并注入到 TempEntrypoint
        # 这样 _to_harl_config() 就能使用正确的路径，而不是生成新的 run_group
        if run_dir is not None:
            from pathlib import Path
            run_dir_path = Path(run_dir)
            
            # 推断基础 results 目录和 run_group
            # 路径格式：{results_dir}/{run_group}/debug_session/result
            # 例如：sources/new_arch/results/260124/1839/22-706-pettingzoo_mw/debug_session/result
            
            # result 的父目录是 debug_session
            debug_session_dir = run_dir_path.parent  # .../debug_session
            run_group_part3 = debug_session_dir.parent  # .../22-706-pettingzoo_mw
            run_group_part2 = run_group_part3.parent  # .../1839
            run_group_part1 = run_group_part2.parent  # .../260124
            results_base = run_group_part1.parent  # .../results
            
            # 重建 run_group
            run_group = f"{run_group_part1.name}/{run_group_part2.name}/{run_group_part3.name}"
            
            # 注入到 TempEntrypoint
            temp_entrypoint._run_group = run_group
            temp_entrypoint._snapshot_results_dir = results_base
        
        harl_cfg = temp_entrypoint._to_harl_config("eval", "debug")
        
        # 4. 设置 checkpoint 路径
        if "train" not in harl_cfg["algo_args"]:
            harl_cfg["algo_args"]["train"] = {}
        harl_cfg["algo_args"]["train"]["model_dir"] = checkpoint_path

        # 5. 创建 runner（会自动加载模型）
        runner_cls = experiment.algo_id.runner_cls
        runner = runner_cls(**harl_cfg)
        logger.info("✓ Runner 已初始化（checkpoint 已自动加载）")

        # 6. 创建单个环境（指定 rank）
        # 直接从 env_id 获取 interface_factory
        factory = experiment.env_id.interface_factory
        if factory is None:
            raise ValueError(
                f"环境 {experiment.env_id} 没有配置 interface_factory，"
                "无法创建 MMARL 环境"
            )

        # 获取环境配置（eval 模式）
        from mmarl.framework.core.configs.configs import BaseEnvConfig
        from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
        from mmarl.framework.core.env.plugins.core.metrics import MetricSpec

        env_cfg: BaseEnvConfig = experiment.env_cfg
        if hasattr(env_cfg, "eval_env_cfg") and env_cfg.eval_env_cfg is not None:
            env_cfg = env_cfg.eval_env_cfg  # type: ignore

        # 应用 playbook（如果有 eval_playbook_specs）
        playbook_specs: list[PlaybookSpec] | None = None
        if hasattr(env_cfg, "eval_playbook_specs") and env_cfg.eval_playbook_specs:
            playbook_specs = env_cfg.eval_playbook_specs  # type: ignore

        metric_cfgs: list[MetricSpec] | None = getattr(env_cfg, "metric_cfgs", None)

        seed = getattr(experiment.algo_cfg, "seed", None)
        seed_value = seed.seed if seed and hasattr(seed, "seed") else 1

        # 如果需要 TensorBoard 记录，启用渲染模式
        render_mode = tensorboard_dir is not None

        env = factory.make_single_env_with_rank(
            seed=seed_value,
            env_cfg=env_cfg,
            playbook_specs=playbook_specs,
            metric_cfgs=metric_cfgs,
            rank=rank,
            is_eval=True,
            render_mode=render_mode,
        )

        logger.info("✓ 环境已创建（rank=%d）", rank)

        # 7. 创建 Session 实例并初始化 RNN 状态
        instance = session_cls(env, runner, tensorboard_dir)
        instance._init_rnn_states()

        return instance

    def _init_rnn_states(self) -> None:
        """初始化 RNN 状态"""
        if self._runner is None:
            return

        # 检查是否有 RNN
        if hasattr(self._runner, "recurrent_n") and self._runner.recurrent_n > 0:
            num_agents = self._runner.num_agents
            recurrent_n = self._runner.recurrent_n
            rnn_hidden_size = self._runner.rnn_hidden_size

            self._rnn_states = np.zeros(
                (1, num_agents, recurrent_n, rnn_hidden_size), dtype=np.float32
            )
            self._masks = np.ones((1, num_agents, 1), dtype=np.float32)
        else:
            self._rnn_states = None
            self._masks = None

    def reset(self) -> np.ndarray:
        """
        重置环境

        :return: 初始观测
        """
        obs, _, available_actions = self.env.reset()

        # 重置 RNN 状态
        if self._rnn_states is not None:
            self._rnn_states.fill(0.0)
            if self._masks is not None:
                self._masks.fill(1.0)

        self._step_idx = 0
        self._episode_idx += 1

        logger.debug("Episode %d 开始", self._episode_idx)

        return np.array(obs)

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        """
        从模型获取动作

        :param obs: 观测数组 [n_agents, obs_dim]
        :return: 动作数组 [n_agents, action_dim]
        """
        if self._runner is None:
            raise RuntimeError("Runner 未初始化")

        # 扩展 batch 维度
        obs_batch = np.expand_dims(obs, axis=0)  # [1, n_agents, obs_dim]

        actions_collector = []
        for agent_id in range(self._runner.num_agents):
            if self._rnn_states is not None and self._masks is not None:
                # RNN 策略
                actions, temp_rnn_state = self._runner.actor[agent_id].act(
                    obs_batch[:, agent_id],
                    self._rnn_states[:, agent_id],
                    self._masks[:, agent_id],
                    None,  # available_actions
                    deterministic=True,
                )
                self._rnn_states[:, agent_id] = _t2n(temp_rnn_state)
            else:
                # 非 RNN 策略
                actions, _ = self._runner.actor[agent_id].act(
                    obs_batch[:, agent_id],
                    None,
                    None,
                    None,
                    deterministic=True,
                )

            actions_collector.append(_t2n(actions))

        # 转置：从 [n_agents, 1, action_dim] 到 [1, n_agents, action_dim]
        actions_array = np.array(actions_collector).transpose(1, 0, 2)
        return actions_array[0]  # 移除 batch 维度

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, bool, dict[str, Any]]:
        """
        执行一步

        :param action: 动作数组 [n_agents, action_dim]
        :return: (obs, rewards, done, info)
        """
        # 扩展 batch 维度（如果需要）
        action_batch = np.expand_dims(action, axis=0)  # [1, n_agents, action_dim]

        # 执行 step
        obs, _, rewards, dones, infos, _ = self.env.step(action_batch[0])

        obs_array = np.array(obs)
        rewards_array = np.array(rewards)
        done = bool(dones[0]) if isinstance(dones, (list, np.ndarray)) else bool(dones)

        # 更新 masks（用于 RNN）
        if self._masks is not None:
            self._masks.fill(0.0 if done else 1.0)

        # 记录到 TensorBoard
        if self._writer is not None:
            self._log_step(
                step=self._step_idx,
                reward=float(rewards_array[0]) if len(rewards_array) > 0 else 0.0,
                obs=obs_array,
            )

        self._step_idx += 1

        return obs_array, rewards_array, done, infos[0] if infos else {}

    def run_episode(self, max_steps: int = 1500) -> dict[str, Any]:
        """
        自动运行完整 episode

        :param max_steps: 最大步数
        :return: Episode 摘要数据
        """
        obs = self.reset()
        total_reward = 0.0
        step_data = []

        for step in range(max_steps):
            action = self.get_action(obs)
            obs, rewards, done, info = self.step(action)

            total_reward += float(rewards[0]) if len(rewards) > 0 else 0.0

            step_data.append(
                {
                    "step": step,
                    "reward": float(rewards[0]) if len(rewards) > 0 else 0.0,
                    "done": done,
                }
            )

            if done:
                break

        summary = {
            "episode": self._episode_idx,
            "total_steps": self._step_idx,
            "total_reward": total_reward,
            "step_data": step_data,
        }

        logger.info(
            "Episode %d 完成：%d 步，总奖励 %.2f",
            self._episode_idx,
            self._step_idx,
            total_reward,
        )

        return summary

    def _log_step(self, step: int, reward: float, obs: np.ndarray) -> None:
        """
        记录一步数据到 TensorBoard

        :param step: 步骤索引
        :param reward: 奖励
        :param obs: 观测数组
        """
        if self._writer is None:
            return

        # 记录 reward
        self._writer.add_scalar("reward", reward, step)

        # 记录 obs 的各个维度（只记录前 20 维，避免过多）
        obs_flat = obs.flatten()
        for i, val in enumerate(obs_flat[:20]):
            self._writer.add_scalar(f"obs/dim_{i}", float(val), step)

        # 记录环境特定数据
        custom_scalars = self._get_custom_scalars()
        for key, val in custom_scalars.items():
            self._writer.add_scalar(key, float(val), step)

        # 记录 MMARL Metrics（per_step 类型）
        if hasattr(self.env, "_metrics") and isinstance(self.env._metrics, list):
            from mmarl.framework.core.env.plugins.core.metrics import BaseMetric

            for metric in self.env._metrics:
                if not isinstance(metric, BaseMetric):
                    continue
                # 情况1：per_step metric（有数据记录）
                if metric._data and len(metric._data) > 0:
                    # 获取最新值
                    latest_value = metric._data[-1]
                    # 使用 metric 名称作为 TensorBoard 标签
                    tag = (
                        f"metrics/{metric.name}"
                        if metric.name
                        else f"metrics/{type(metric).__name__}"
                    )
                    self._writer.add_scalar(tag, float(latest_value), step)
                # 情况2：副作用型 metric（如 TransientPhaseMetric，更新 root_env 但不记录数据）
                elif hasattr(self.env, "root_env") and self.env.root_env is not None:
                    # 特殊处理：TransientPhaseMetric 更新 system_phase_code
                    if (
                        "phase" in metric.name.lower()
                        or "TransientPhaseMetric" in type(metric).__name__
                    ):
                        if hasattr(self.env.root_env, "system_phase_code"):
                            phase_code = getattr(self.env.root_env, "system_phase_code", None)
                            if phase_code is not None:
                                tag = (
                                    f"metrics/{metric.name}"
                                    if metric.name
                                    else "metrics/phase"
                                )
                                self._writer.add_scalar(tag, float(phase_code), step)

        # 记录渲染帧
        frame = self._get_render_frame()
        if frame is not None:
            # TensorBoard 期望 (C, H, W) 格式
            if len(frame.shape) == 3:
                frame_chw = np.transpose(frame, (2, 0, 1))
                self._writer.add_image("render/frame", frame_chw, step)

    @abstractmethod
    def _get_custom_scalars(self) -> dict[str, float]:
        """
        子类实现：返回环境特定的标量数据

        :return: 标量数据字典（键为 TensorBoard 标签，值为标量值）
        """
        pass

    @abstractmethod
    def _get_render_frame(self) -> np.ndarray | None:
        """
        子类实现：返回当前渲染帧

        :return: 渲染帧数组 (H, W, C)，如果不支持渲染则返回 None
        """
        pass

    def close(self) -> None:
        """清理资源"""
        if self._writer is not None:
            self._writer.close()
            logger.info("✓ TensorBoard writer 已关闭")

        if self.env is not None:
            if hasattr(self.env, "close"):
                self.env.close()

        if self._runner is not None:
            if hasattr(self._runner, "close"):
                self._runner.close()
