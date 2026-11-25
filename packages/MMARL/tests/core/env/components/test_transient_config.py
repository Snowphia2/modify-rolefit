"""暂态配置默认值测试"""

from mmarl.framework.core.env.components.transient.config import (
    TransientDetectorConfig,
    PhaseAdaptiveRewardConfig,
)


def test_transient_detector_config_defaults():
    cfg = TransientDetectorConfig()
    assert cfg.window_size > 0
    assert cfg.delta_steady > 0
    assert cfg.delta_collapse > cfg.delta_steady


def test_phase_adaptive_reward_config_defaults():
    cfg = PhaseAdaptiveRewardConfig()
    assert cfg.collapse_penalty < 0
    assert cfg.global_scale > 0
