"""仅本实验启用异构路口适配。"""

from mmarl.framework.core.configs.configs import CheckpointConfig, ExperimentConfig
from mmarl.framework.core.runtime.entrypoints.eval import BaseEvalEntrypoint
from mmarl.framework.core.runtime.entrypoints.render import BaseRenderEntrypoint
from mmarl.framework.core.runtime.entrypoints.train import BaseTrainEntrypoint



class TrainEntrypoint(BaseTrainEntrypoint):
    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig | None = None):
        super().__init__(experiment, checkpoint)

    def run(self, exp_name: str | None = None, mnemonic: str | None = None) -> None:
        super().run(exp_name, mnemonic)
        # 即使训练轮数不足一个评估间隔，也保存最终可续训权重；不覆盖 best。
        assert self._runner is not None
        self._runner.save_checkpoint('latest')


class EvalEntrypoint(BaseEvalEntrypoint):
    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        super().__init__(experiment, checkpoint)


class RenderEntrypoint(BaseRenderEntrypoint):
    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        super().__init__(experiment, checkpoint)
