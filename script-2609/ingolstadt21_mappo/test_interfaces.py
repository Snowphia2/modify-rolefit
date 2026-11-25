"""真实短回合检查21控制器尺寸、动作掩码和两种学习器的梯度更新。"""

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch

from mmarl_custom.customized_envs.sumo_ingolstadt.entrypoint import TrainEntrypoint
from mmarl_custom.customized_envs.sumo_ingolstadt.dtde_entrypoint import DTDETrainEntrypoint
from mmarl_custom.customized_envs.sumo_ingolstadt.dtde_entrypoint import DTDEEvalEntrypoint
from mmarl_custom.customized_envs.sumo_ingolstadt.dtde_runner import IndependentCritics
from mmarl_custom.customized_envs.sumo_ingolstadt.overrides.interface import IngolstadtLibraryEnv
from mmarl_custom.customized_envs.sumo_ingolstadt21.exp_config import (
    Ingolstadt21Config, Ingolstadt21DTDEConfig,
    Ingolstadt21EnvConfig, Ingolstadt21DTDEEnvConfig,
)
from mmarl.framework.core.configs.configs import CheckpointConfig


@pytest.mark.parametrize('local', [False, True])
def test_episode_shapes_and_rewards(local: bool, tmp_path: Path) -> None:
    config = Ingolstadt21DTDEEnvConfig if local else Ingolstadt21EnvConfig
    env = IngolstadtLibraryEnv(config(num_seconds=40, trajectory_dir=str(tmp_path)))
    try:
        obs, state, available = env.reset()
        assert np.asarray(obs).shape == (21, 68)
        assert np.asarray(state).shape == (21, 68 if local else 1428)
        assert set(env.phase_count) == {2, 3, 4}
        assert [int(mask.sum()) for mask in available] == env.phase_count
        before = env.root.sim_step
        with pytest.raises(ValueError, match='invalid'):
            env.step([env.max_phases] * 21)
        assert env.root.sim_step == before
        for i in range(4):
            obs, state, rewards, dones, _, _ = env.step([i % n for n in env.phase_count])
            assert np.isfinite(obs).all() and np.isfinite(state).all()
            if local:
                np.testing.assert_array_equal(obs, state)
                np.testing.assert_array_equal(np.asarray(rewards)[:, 0], -env.queues())
            else:
                np.testing.assert_allclose(rewards, -env.queues().mean())
            assert all(dones) == (i == 3)
        assert env.root.sim_step == 57640
        with np.load(next(tmp_path.glob('*.npz'))) as trajectory:
            assert trajectory['observations'].shape == (5, 21, 68)
            assert trajectory['actions'].shape == (4, 21)
    finally:
        env.close()


@pytest.mark.parametrize('local', [False, True])
def test_bootstrap_and_one_update(local: bool, tmp_path: Path) -> None:
    cfg = Ingolstadt21DTDEConfig() if local else Ingolstadt21Config()
    cfg.env_cfg.num_seconds = 40
    cfg.env_cfg.__post_init__()
    cfg.env_cfg.trajectory_dir = None
    algo = cfg.train_algo_cfg
    algo.train.n_rollout_threads = 1
    algo.train.episode_length = 4
    algo.train.num_env_steps = 4
    algo.train.log_interval = 1
    algo.device.cuda = False
    algo.device.torch_threads = 1
    algo.eval.use_eval = False
    algo.algo.ppo_epoch = 1
    algo.algo.actor_num_mini_batch = 1
    algo.algo.critic_num_mini_batch = 1
    entry_cls = DTDETrainEntrypoint if local else TrainEntrypoint
    entry = entry_cls(cast(Any, cfg).to_experiment())
    entry._new_arch_results_dir = tmp_path
    entry._new_arch_logs_dir = tmp_path / 'logs'
    wrapper = None
    try:
        wrapper = entry._build_runner('train')
        runner = wrapper.bootstrap()
        assert runner.num_agents == 21
        if local:
            assert isinstance(runner.critic, IndependentCritics)
            assert len(runner.actor) == 21
            assert len({id(a.actor_optimizer) for a in runner.actor}) == 21
            assert len({id(c.critic_optimizer) for c in runner.critic.members}) == 21
        else:
            assert runner.share_param
        before = [p.detach().clone() for p in runner.actor[0].actor.parameters()]
        runner.warmup()
        runner.prep_rollout()
        for step in range(4):
            values, actions, log_probs, hidden, critic_hidden = runner.collect(step)
            obs, state, rewards, dones, infos, available = runner.envs.step(actions)
            runner.insert((obs, state, rewards, dones, infos, available,
                           values, actions, log_probs, hidden, critic_hidden))
        runner.compute()
        runner.prep_training()
        actor_info, critic_info = runner.train()
        assert all(torch.isfinite(torch.as_tensor(value).detach()).all()
                   for info in actor_info for value in info.values())
        assert all(torch.isfinite(torch.as_tensor(value).detach()).all() for value in critic_info.values())
        after = list(runner.actor[0].actor.parameters())
        assert any(not torch.equal(a, b) for a, b in zip(before, after, strict=True))
        assert all(torch.isfinite(p).all() for actor in runner.actor for p in actor.actor.parameters())
        # 公开保存接口不能改变默认保存目录；独立critic及归一化统计可恢复。
        save_dir = runner.save_dir
        wrapper.save_checkpoint('latest')
        assert runner.save_dir == save_dir
        if local:
            checkpoint = Path(save_dir) / 'latest'
            cfg.eval_env_cfg.num_seconds = 40
            cfg.eval_env_cfg.__post_init__()
            cfg.eval_algo_cfg.device.cuda = False
            cfg.eval_algo_cfg.train.n_rollout_threads = 1
            cfg.eval_algo_cfg.eval.n_eval_rollout_threads = 1
            cfg.mode = cast(Any, 'eval')
            entry = DTDEEvalEntrypoint(cast(Any, cfg).to_experiment(), CheckpointConfig(path=str(checkpoint)))
            entry._new_arch_results_dir = tmp_path / 'restored'
            entry._new_arch_logs_dir = tmp_path / 'restored_logs'
            restored = None
            try:
                entry._build_runner_with_checkpoint('eval', 'restore_test', str(checkpoint))
                restored = entry._runner
                restored_runner = restored.bootstrap()
                for key, value in runner.critic.critic.state_dict().items():
                    torch.testing.assert_close(value, restored_runner.critic.critic.state_dict()[key], rtol=0, atol=0)
                for original_actor, restored_actor in zip(runner.actor, restored_runner.actor, strict=True):
                    for key, value in original_actor.actor.state_dict().items():
                        torch.testing.assert_close(value, restored_actor.actor.state_dict()[key], rtol=0, atol=0)
            finally:
                if restored is not None:
                    restored.close()
    finally:
        if wrapper is not None:
            wrapper.close()
