"""
BaseRenderEntrypoint: Render 入口基类

设计原则：
- 单一职责：只负责渲染流程
- 复用 checkpoint 解析：继承自 BaseEvalEntrypoint
- 框架简洁：只提供核心能力（render + export_gif）
- 扩展机制：通过 _export_additional_data() hook 支持环境特定功能
"""

import argparse
import os
from typing import Any

from mmarl.framework.core.runtime.entrypoints.eval import BaseEvalEntrypoint
from common_logger import get_logger

logger = get_logger(__name__)

# 设置 pygame 虚拟显示驱动（用于无头服务器环境）
os.environ["SDL_VIDEODRIVER"] = "dummy"


class BaseRenderEntrypoint(BaseEvalEntrypoint):
    """
    Render 入口基类

    职责：
    - 复用 checkpoint 解析逻辑（继承自 BaseEvalEntrypoint）
    - 调用 runner.render() 获取渲染数据
    - 导出 GIF 动画（框架核心功能）
    - 提供 hook 供子类扩展（环境特定数据导出）

    子类只需：
    ```python
    class RenderEntrypoint(BaseRenderEntrypoint):
        def __init__(self):
            super().__init__(eval_experiment, checkpoint_config)

        def _export_additional_data(self, render_result: dict) -> None:
            # 可选：实现环境特定数据导出
            pass

    if __name__ == "__main__":
        RenderEntrypoint.cli_entrypoint()
    ```
    """

    def run(self, exp_name: str | None = None) -> None:
        """
        Render 流程

        :param exp_name: 实验名称（None 时自动推断）
        """
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 1. 自动推断 exp_name
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        if exp_name is None:
            exp_name = self.get_default_exp_name()

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 2. 解析 checkpoint 路径（继承自父类）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        checkpoint_path = self._resolve_checkpoint()
        logger.info("✓ 加载 checkpoint: %s", checkpoint_path)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 3. 设置 results 目录（render 结果）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        self._setup_results_dir()

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 4. 构造 runner（注入 checkpoint）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        self._build_runner_with_checkpoint("render", exp_name, checkpoint_path)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 5. 执行 render
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        render_result = self._do_render()

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 6. 导出 GIF（框架核心功能）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        rgb_array = render_result.get("rgb_array")
        rewards_arr = render_result.get("rewards_arr", [])

        if rgb_array is not None:
            algo_name = self.experiment.algo_id.value
            env_name = self.experiment.env_id.harl_name
            config_name = f"[{algo_name}]<{env_name}>_{exp_name}"

            output_dir = self._setup_results_dir()
            self._export_gif(
                config_name=config_name,
                frames_arr=rgb_array,
                rewards_arr=rewards_arr,
                output_dir=output_dir,
            )

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 7. 调用 override hook（环境特定功能）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        self._export_additional_data(render_result)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 8. 清理资源
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        if self._runner is not None:
            if (
                hasattr(self._runner, "eval_envs")
                and self._runner.eval_envs is not None
            ):
                self._runner.eval_envs.close()
            self._runner.close()

    def _create_render_collector(self):
        """
        Override hook：创建环境特定的数据收集器

        子类可覆写此方法，返回自定义的 Collector。
        默认返回 None（不收集额外数据）。

        :return: BaseRenderDataCollector 或 None
        """
        return None

    def _do_render(self) -> dict[str, Any]:
        """
        执行 render，返回统一的数据结构

        :return: 包含渲染结果的字典
            - rgb_array: 帧数组列表
            - rewards_arr: 奖励数组列表
            - 其他字段：由 collector 收集的数据（可选）
        """

        if self._runner is None:
            raise RuntimeError("Runner 未初始化")

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 创建并注入 collector
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        collector = self._create_render_collector()
        if collector:
            self._runner.set_render_collector(collector)

        render_mode = "rgb_array"

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 调用 runner.render()
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        result = self._runner.render(render_mode)

        if result is None:
            return {}

        # 解包返回值（统一协议：3 元组；兼容旧版 2/4 元组）
        if isinstance(result, tuple):
            if len(result) == 3:
                rgb_array, rewards_arr, extra_data = result
            elif len(result) == 4:
                rgb_array, rewards_arr, episode_obses_arr, lidar_obs_arr = result
                extra_data = {
                    "episode_obses_arr": episode_obses_arr,
                    "lidar_obs_arr": lidar_obs_arr,
                }
            elif len(result) == 2:
                rgb_array, rewards_arr = result
                extra_data = {}
            else:
                raise ValueError(f"不支持的 render 返回结构: tuple[{len(result)}]")
        else:
            raise TypeError(f"render 返回值类型错误: {type(result)}")

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 调试信息：检查渲染结果
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        if rgb_array is None:
            logger.warning("rgb_array 为 None")
        elif len(rgb_array) == 0:
            logger.warning("rgb_array 为空列表")
        else:
            logger.info("✓ 成功获取 %d 个 episode 的渲染数据", len(rgb_array))
            # 检查每个 episode 的帧数据
            for i, episode_frames in enumerate(rgb_array):
                if episode_frames is None:
                    logger.debug("Episode %d: frames 为 None", i)
                elif len(episode_frames) == 0:
                    logger.debug("Episode %d: frames 为空列表", i)
                else:
                    none_count = sum(1 for f in episode_frames if f is None)
                    if none_count > 0:
                        logger.debug(
                            "Episode %d: %d/%d 帧为 None",
                            i,
                            none_count,
                            len(episode_frames),
                        )
                    else:
                        logger.debug("Episode %d: %d 帧全部有效", i, len(episode_frames))

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 统一返回字典结构（merge collector 数据）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        return {
            "rgb_array": rgb_array,
            "rewards_arr": rewards_arr,
            **extra_data,  # 展开 collector 的结果
        }

    def _export_additional_data(self, render_result: dict[str, Any]) -> None:
        """
        Override hook：导出环境特定数据

        子类可覆写此方法实现：
        - MultiWalker: 保存观测数据、激光雷达数据
        - 其他环境: 自定义导出逻辑

        默认实现：什么都不做

        :param render_result: 渲染结果字典
            - rgb_array: 帧数组列表
            - rewards_arr: 奖励数组列表
            - 其他字段：由 collector 收集的数据（可选）
        """
        pass

    @classmethod
    def cli_entrypoint(cls, **kwargs: Any) -> None:
        """
        标准 CLI 入口点：解析命令行参数并运行渲染

        用法：
        ```python
        if __name__ == "__main__":
            RenderEntrypoint.cli_entrypoint()
        ```

        高级用法（命令行覆盖 checkpoint）：
        ```bash
        python render.py --checkpoint /path/to/models
        python render.py --exp-name my_render
        ```

        :param kwargs: 可选参数
            - experiment_override: 覆盖实验配置
            - checkpoint_override: 覆盖 checkpoint 配置
        """
        # 创建命令行参数解析器
        parser = argparse.ArgumentParser(description="运行渲染实验")
        parser.add_argument(
            "--exp-name",
            type=str,
            default=None,
            help="实验名称（默认自动推断）",
        )
        parser.add_argument(
            "--checkpoint",
            type=str,
            default=None,
            help="覆盖 checkpoint 路径（显式指定）",
        )
        parser.add_argument(
            "--from-experiment",
            type=str,
            default=None,
            help="从训练实验名查找 checkpoint",
        )
        parser.add_argument(
            "--seed",
            type=int,
            default=None,
            help="指定 seed（配合 --from-experiment 使用）",
        )

        # 解析参数
        args = parser.parse_args()

        # 实例化 Entrypoint
        experiment_override = kwargs.get("experiment_override", None)
        checkpoint_override = kwargs.get("checkpoint_override", None)

        if experiment_override is not None and checkpoint_override is not None:
            instance = cls(experiment_override, checkpoint_override)
        else:
            instance = cls()  # type: ignore[call-arg]

        # 命令行覆盖 checkpoint
        if args.checkpoint is not None:
            instance.checkpoint.path = args.checkpoint
        elif args.from_experiment is not None:
            instance.checkpoint.from_experiment = args.from_experiment
            if args.seed is not None:
                instance.checkpoint.seed = args.seed

        # 运行渲染
        instance.run(exp_name=args.exp_name)
