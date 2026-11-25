"""
分阶段 Weight 课程学习调试运行配置

使用 DEBUG_SESSION 模式进行脚本化调试：
- 支持 VSCode Debugger 断点调试
- 自动记录到 TensorBoard（标量 + 渲染帧）
- 通过命令行参数覆盖配置（rank、checkpoint 等）

使用方法：
1. 基础运行（TensorBoard 日志自动生成到标准 logs 目录）：
   uv run -m sources.new_arch.runs.260112.split_weight_curriculum.debug

2. 覆盖 rank：
   uv run -m sources.new_arch.runs.260112.split_weight_curriculum.debug \
       debug_session.rank=5

3. 禁用 TensorBoard 记录：
   uv run -m sources.new_arch.runs.260112.split_weight_curriculum.debug \
       debug_session.tensorboard_dir=null

4. 自定义 TensorBoard 路径（特殊调试场景）：
   uv run -m sources.new_arch.runs.260112.split_weight_curriculum.debug \
       debug_session.tensorboard_dir="/tmp/my_debug_logs"
"""

from dataclasses import dataclass, field

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core.configs.hydra_config import RunMode, DebugSessionConfig
from mmarl_custom.customized_envs.multiwalker_transient_continuous import (
    MultiWalkerTransientContinuousEnv,
)
from mmarl_custom.customized_envs.multiwalker_transient_continuous.exp_config import (
    SplitWeightRunConfig,
)


@dataclass
class RunConfig(SplitWeightRunConfig):
    """本次运行配置"""

    mode: RunMode = RunMode.DEBUG_SESSION
    debug_session: DebugSessionConfig = field(
        default_factory=lambda: DebugSessionConfig(
            rank=1,  # 默认 rank
            tensorboard_dir="auto",  # 自动生成标准路径 logs/{run_group}/debug_session/tensorboard/
            max_steps=2000,  # 最大步数
        )
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数：运行 DebugSession 模式"""
    MultiWalkerTransientContinuousEnv.run(cfg)


if __name__ == "__main__":
    main()
