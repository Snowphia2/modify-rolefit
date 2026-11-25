"""通过统一工厂装配独立PPO，训练、评估、渲染使用同一扩展点。"""

from typing import Any
from mmarl_custom.learning.independent_ppo import DTDEPolicyRunner, OnPolicyIndependentRunner
from .entrypoint import EvalEntrypoint, RenderEntrypoint, TrainEntrypoint


class IndependentRunnerMixin:
    def create_runner(self, runner_cls: type[Any], harl_cfg: dict[str, Any]) -> DTDEPolicyRunner:
        return DTDEPolicyRunner(OnPolicyIndependentRunner, harl_cfg)


class DTDETrainEntrypoint(IndependentRunnerMixin, TrainEntrypoint):
    pass


class DTDEEvalEntrypoint(IndependentRunnerMixin, EvalEntrypoint):
    pass


class DTDERenderEntrypoint(IndependentRunnerMixin, RenderEntrypoint):
    pass
