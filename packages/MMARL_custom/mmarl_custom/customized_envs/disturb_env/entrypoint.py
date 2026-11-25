"""
disturb_env Entrypoint 类

提供三个模式的 Entrypoint：train、eval、render
"""

import json
from typing import Any

from mmarl.framework.core.runtime.entrypoints.train import BaseTrainEntrypoint
from mmarl.framework.core.runtime.entrypoints.eval import BaseEvalEntrypoint
from mmarl.framework.core.runtime.entrypoints.render import BaseRenderEntrypoint
from mmarl.framework.core.configs.configs import ExperimentConfig, CheckpointConfig
from mmarl.framework.envs.multiwalker.mmarl import MultiWalkerRenderCollector

from .overrides import DisturbEnvOverrideConfig


class TrainEntrypoint(BaseTrainEntrypoint):
    """
    disturb_env 训练入口

    继承 BaseTrainEntrypoint，提供标准的训练流程。
    启用 Override 配置，注入自定义环境类。
    """

    def __init__(self, experiment: ExperimentConfig):
        """初始化训练入口"""
        # 启用 Override 配置
        override_cfg = DisturbEnvOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment)


class EvalEntrypoint(BaseEvalEntrypoint):
    """
    disturb_env 评估入口

    继承 BaseEvalEntrypoint，提供标准的评估流程。
    启用 Override 配置，注入自定义环境类。
    """

    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        """初始化评估入口"""
        # 启用 Override 配置
        override_cfg = DisturbEnvOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment, checkpoint)


class RenderEntrypoint(BaseRenderEntrypoint):
    """
    disturb_env 渲染入口

    继承 BaseRenderEntrypoint，提供标准的渲染流程：
    - 自动加载 checkpoint（从 checkpoint_cfg 配置）
    - 支持命令行覆盖 checkpoint 路径
    - 导出 GIF 动画（框架核心功能）
    - 保存 MultiWalker 观测数据（通过 override hook 扩展）

    扩展功能：
    - 保存 episode_obses_arr 到 JSON（MultiWalker 特有）
    - 保存 lidar_obs_arr 到 JSON（MultiWalker 特有）
    """

    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        """初始化 Render 入口"""
        # 启用 Override 配置
        override_cfg = DisturbEnvOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment, checkpoint)

    def _create_render_collector(self):
        """
        创建 MultiWalker 数据收集器

        返回 MultiWalkerRenderCollector 实例，用于收集 render 过程中的观测数据。
        """
        return MultiWalkerRenderCollector()

    def _export_additional_data(self, render_result: dict[str, Any]) -> None:
        """
        导出 MultiWalker 特定数据

        保存观测数据和激光雷达数据到 JSON 文件。
        数据由 MultiWalkerRenderCollector 收集，通过 collector hook 机制注入。

        :param render_result: 渲染结果字典
            - rgb_array: 帧数组列表
            - rewards_arr: 奖励数组列表
            - episode_obses_arr: 观测数据（由 collector 收集）
            - lidar_obs_arr: 激光雷达数据（由 collector 收集）
        """
        # 数据已经在 render_result 中（通过 collector 收集）
        episode_obses_arr = render_result.get("episode_obses_arr")
        lidar_obs_arr = render_result.get("lidar_obs_arr")

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 如果没有观测数据，直接返回
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        if episode_obses_arr is None:
            return

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 生成配置名称（用于文件名）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        algo_name = self.experiment.algo_id.value
        env_name = self.experiment.env_id.harl_name
        exp_name = self.get_default_exp_name()
        config_name = f"[{algo_name}]<{env_name}>_{exp_name}"

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 创建数据目录
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        output_dir = self._setup_results_dir()
        data_dir = output_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 保存 episode observations
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        episode_json_path = data_dir / f"{config_name}_episode_obses.json"

        # 将 numpy 数组转换为列表以便 JSON 序列化
        episode_obses_serializable = []
        for episode in episode_obses_arr:
            episode_serializable = []
            for agent_obses in episode:
                episode_serializable.append(
                    [
                        obs.tolist() if hasattr(obs, "tolist") else obs
                        for obs in agent_obses
                    ]
                )
            episode_obses_serializable.append(episode_serializable)

        with open(episode_json_path, "w", encoding="utf-8") as f:
            json.dump(episode_obses_serializable, f, ensure_ascii=False)

        print(f"Episode observations 已保存到: {episode_json_path}")

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 保存 lidar observations
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        if lidar_obs_arr is not None:
            lidar_json_path = data_dir / f"{config_name}_lidar_obs.json"
            with open(lidar_json_path, "w", encoding="utf-8") as f:
                json.dump(lidar_obs_arr, f, ensure_ascii=False)

            print(f"Lidar observations 已保存到: {lidar_json_path}")

