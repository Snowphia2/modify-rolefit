"""AlgoId 与 EnvId 基本行为测试"""

from mmarl.framework.core.configs.algo_id import AlgoId
from mmarl.framework.core.configs.env_id import EnvId
from mmarl.framework.core.env.interface_factory import BaseInterfaceFactory


class DummyRunner:
    pass


def test_algo_id_returns_cached_runner_cls():
    AlgoId.MAPPO._runner_cls = DummyRunner  # type: ignore[attr-defined]
    assert AlgoId.MAPPO.runner_cls is DummyRunner


def test_algo_id_harl_name():
    assert AlgoId.MAPPO.harl_name == "mappo"


def test_env_id_harl_name_and_factory():
    env_id = EnvId.PETTINGZOO_MW
    assert env_id.harl_name == "pettingzoo_mw"
    assert isinstance(env_id.interface_factory, BaseInterfaceFactory)
