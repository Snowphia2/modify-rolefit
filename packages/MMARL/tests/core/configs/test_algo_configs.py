"""算法配置默认值测试"""

from mmarl.framework.core.configs.algo_configs import (
    BaseMAPPOAlgoConfig,
    BaseHAPPOAlgoConfig,
    BaseHASACAlgoConfig,
    BaseMADDPGAlgoConfig,
)
from mmarl.framework.core.configs.algo_id import AlgoId


def test_base_mappo_defaults():
    cfg = BaseMAPPOAlgoConfig()
    assert cfg.algo_id == AlgoId.MAPPO
    assert cfg.algo.share_param is True
    assert cfg.algo.fixed_order is True
    assert cfg.algo.ppo_epoch == 5
    assert cfg.algo.actor_num_mini_batch == 2


def test_base_happo_defaults():
    cfg = BaseHAPPOAlgoConfig()
    assert cfg.algo_id == AlgoId.HAPPO
    assert cfg.algo.share_param is False
    assert cfg.algo.fixed_order is False


def test_base_hasac_defaults():
    cfg = BaseHASACAlgoConfig()
    assert cfg.algo_id == AlgoId.HASAC
    assert cfg.train.warmup_steps > 0
    assert cfg.eval.use_eval is True


def test_base_maddpg_defaults():
    cfg = BaseMADDPGAlgoConfig()
    assert cfg.algo_id == AlgoId.MADDPG
    assert cfg.algo.fixed_order is True
