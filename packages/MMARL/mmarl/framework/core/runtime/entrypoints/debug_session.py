"""
BaseDebugSessionEntrypoint: DebugSession 入口基类

设计原则：
- 单一职责：只负责 DebugSession 调试流程
- 复用 checkpoint 解析：继承自 BaseEvalEntrypoint
- 通过 Hydra 配置：支持命令行参数覆盖
"""

from pathlib import Path

from mmarl.framework.core.runtime.entrypoints.eval import BaseEvalEntrypoint
from mmarl.framework.core.configs.configs import ExperimentConfig, CheckpointConfig
from mmarl.framework.core.configs.hydra_config import DebugSessionConfig
from common_logger import get_logger

logger = get_logger(__name__)


class BaseDebugSessionEntrypoint(BaseEvalEntrypoint):
    """
    DebugSession 入口基类

    职责：
    - 从配置中读取 debug_session 参数
    - 解析 checkpoint 路径（复用父类逻辑）
    - 创建 DebugSession
    - 运行 session.run_episode()
    - 输出结果

    使用方式：
    ```python
    class DebugSessionEntrypoint(BaseDebugSessionEntrypoint):
        def __init__(self, experiment, checkpoint, debug_session_cfg):
            super().__init__(experiment, checkpoint, debug_session_cfg)
    ```
    """

    def __init__(
        self,
        experiment: ExperimentConfig,
        checkpoint: CheckpointConfig,
        debug_session_cfg: DebugSessionConfig,
    ):
        """
        初始化 DebugSession 入口

        :param experiment: 实验配置对象
        :param checkpoint: Checkpoint 配置
        :param debug_session_cfg: 调试会话配置
        """
        super().__init__(experiment, checkpoint)
        self.debug_session_cfg = debug_session_cfg

    def _resolve_tensorboard_dir(self) -> str | None:
        """
        解析 TensorBoard 目录路径

        规则：
        - "auto"：自动生成路径 logs/{run_group}/debug_session/tensorboard/
        - None：不记录日志
        - 其他字符串：使用自定义路径

        :return: TensorBoard 目录路径（字符串）或 None
        """
        cfg_dir = self.debug_session_cfg.tensorboard_dir

        if cfg_dir == "auto":
            # 自动生成：logs/{run_group}/debug_session/tensorboard/
            # _new_arch_logs_dir 已经由 BaseCustomizedEnv.run() 设置
            # 格式为 logs/{run_group}/debug_session/
            if self._new_arch_logs_dir is None:
                logger.warning(
                    "_new_arch_logs_dir 未设置，无法自动生成 TensorBoard 路径，"
                    "将使用默认路径 ./tb_logs/debug_rank%d",
                    self.debug_session_cfg.rank,
                )
                return f"./tb_logs/debug_rank{self.debug_session_cfg.rank}"

            # 在 logs 目录下创建 tensorboard 子目录
            tensorboard_path = Path(self._new_arch_logs_dir) / "tensorboard"
            tensorboard_path.mkdir(parents=True, exist_ok=True)
            return str(tensorboard_path.resolve())
        elif cfg_dir is None:
            return None
        else:
            # 自定义路径：直接使用
            return cfg_dir

    def _init_wandb_for_debug_session(self, tensorboard_dir: str | None) -> None:
        """
        在 DebugSession 创建之前初始化 wandb

        关键时序：
        - 必须在 SummaryWriter 创建之前调用 wandb.tensorboard.patch()
        - 在 DebugSession.create() 之前调用此方法

        :param tensorboard_dir: TensorBoard 日志目录路径
        """
        if self.experiment.wandb is None or not self.experiment.wandb.enabled:
            return

        import wandb
        from mmarl.framework.core.configs.configs import WandbConfig

        wandb_cfg: WandbConfig = self.experiment.wandb

        # ════════════════════════════════════════════════════════════════
        # 关键：在 SummaryWriter 创建前 patch tensorboard
        # ════════════════════════════════════════════════════════════════
        if wandb_cfg.sync_tensorboard and tensorboard_dir:
            wandb.tensorboard.patch(root_logdir=tensorboard_dir)  # type: ignore
            logger.info("✓ wandb.tensorboard.patch() 已调用: %s", tensorboard_dir)

        # ════════════════════════════════════════════════════════════════
        # 生成 run_group（用于 wandb group）
        # ════════════════════════════════════════════════════════════════
        if wandb_cfg.group and wandb_cfg.group != "default":
            run_group = wandb_cfg.group
        else:
            # 使用父类方法生成 run_group
            run_group = self._generate_run_group("debug_session")

        # ════════════════════════════════════════════════════════════════
        # 生成 run name（用户配置优先）
        # ════════════════════════════════════════════════════════════════
        run_name = (
            wandb_cfg.name
            if wandb_cfg.name
            else self._generate_run_name(f"debug_rank{self.debug_session_cfg.rank}")
        )

        # ════════════════════════════════════════════════════════════════
        # 准备 tags
        # ════════════════════════════════════════════════════════════════
        tags = list(wandb_cfg.tags)
        tags.append(self.experiment.env_id.harl_name)
        tags.append(self.experiment.algo_id.harl_name)
        tags.append("debug_session")
        tags.append(f"rank_{self.debug_session_cfg.rank}")

        # ════════════════════════════════════════════════════════════════
        # 准备 config
        # ════════════════════════════════════════════════════════════════
        config = {
            "rank": self.debug_session_cfg.rank,
            "max_steps": self.debug_session_cfg.max_steps,
            "env_id": self.experiment.env_id.harl_name,
            "algo_id": self.experiment.algo_id.harl_name,
        }

        # ════════════════════════════════════════════════════════════════
        # 初始化 wandb
        # ════════════════════════════════════════════════════════════════
        wandb.init(
            project=wandb_cfg.project,
            config=config,
            sync_tensorboard=wandb_cfg.sync_tensorboard,
            group=run_group,
            job_type="debug_session",
            name=run_name,
            tags=tags,
        )

        logger.info("✓ wandb 已初始化: project=%s, group=%s, name=%s", wandb_cfg.project, run_group, run_name)

    def run(self, exp_name: str | None = None) -> None:
        """
        DebugSession 流程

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
        results_dir = self._setup_results_dir()

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 3. 解析 TensorBoard 路径
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        tensorboard_dir = self._resolve_tensorboard_dir()

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 3.5. 初始化 wandb（必须在 DebugSession 创建之前）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        self._init_wandb_for_debug_session(tensorboard_dir)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 4. 创建 DebugSession
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        from mmarl.framework.core.runtime.plugins.optional.debug import DebugSession

        # DebugSession.create() 现在可以直接接受 ExperimentConfig
        session = DebugSession.create(
            customized_env_cls=None,  # 不需要，会根据 env_id 自动选择
            config=self.experiment,  # 直接传入 ExperimentConfig
            checkpoint_path=checkpoint_path,
            rank=self.debug_session_cfg.rank,
            tensorboard_dir=tensorboard_dir,  # 使用解析后的路径
            run_dir=results_dir,  # ✨ 传入框架标准路径（避免 HARL 使用默认相对路径）
        )

        logger.info("✓ DebugSession 已创建（rank=%d）", self.debug_session_cfg.rank)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 5. 运行 episode
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        summary = session.run_episode(max_steps=self.debug_session_cfg.max_steps)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 6. 输出结果
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        logger.info(
            "✓ Episode 完成：%d 步，总奖励 %.2f",
            summary["total_steps"],
            summary["total_reward"],
        )

        if tensorboard_dir:
            logger.info("✓ TensorBoard 日志：%s", tensorboard_dir)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 7. 清理资源
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        session.close()

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 7.5. 完成 wandb（如果已初始化）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        if self.experiment.wandb is not None and self.experiment.wandb.enabled:
            import wandb

            wandb.finish()
            logger.info("✓ wandb 已完成")

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 8. 输出 TensorBoard 启动命令（使用 print 避免换行）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        if tensorboard_dir:
            print(f"tensorboard --logdir={tensorboard_dir}")
