"""只做环境、前向推理、数据隔离和存储检查；不执行梯度更新。"""

from pathlib import Path
from dataclasses import asdict
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import torch
from harl.common.buffers.on_policy_critic_buffer_fp import OnPolicyCriticBufferFP

from mmarl_custom.customized_envs.sumo_ingolstadt.dtde_config import IngolstadtDTDEConfig, DTDEEnvConfig
from mmarl_custom.customized_envs.sumo_ingolstadt.dtde_entrypoint import DTDETrainEntrypoint
from mmarl_custom.customized_envs.sumo_ingolstadt.dtde_runner import IndependentCritics, OnPolicyIndependentRunner
from mmarl_custom.customized_envs.sumo_ingolstadt.overrides.interface import IngolstadtLibraryEnv


def test_local_observations_rewards_and_returns(tmp_path: Path) -> None:
    cfg = IngolstadtDTDEConfig()
    assert not cfg.train_algo_cfg.algo.share_param
    assert cfg.env_cfg.to_harl_env_args()['state_type'] == 'FP'
    assert cfg.eval_env_cfg.decentralized
    algo = asdict(cfg.train_algo_cfg)
    args = {**algo['train'], **algo['model'], **algo['algo']}
    args.update(episode_length=4, n_rollout_threads=2)
    env = IngolstadtLibraryEnv(DTDEEnvConfig(num_seconds=40))
    try:
        obs, state, _ = env.reset()
        np.testing.assert_array_equal(obs, state)
        assert np.asarray(state).shape == (7, 47)
        _, _, rewards, _, _, _ = env.step([0] * 7)
        np.testing.assert_array_equal(np.asarray(rewards)[:, 0], -env.queues())
        critics = IndependentCritics(args, env.share_observation_space[0], 7, torch.device('cpu'))
        assert len({id(c.critic_optimizer) for c in critics.members}) == 7
        parameter_sets = [{id(p) for p in member.critic.parameters()} for member in critics.members]
        assert all(not parameter_sets[i] & parameter_sets[j] for i in range(7) for j in range(i))
        batch = np.tile(np.asarray(obs), (2, 1))
        hidden = np.zeros((14, 1, 64), dtype=np.float32)
        masks = np.ones((14, 1), dtype=np.float32)
        with torch.no_grad():
            before, _ = critics.get_values(batch, hidden, masks)
            changed = batch.copy()
            changed[1::7] = 1 - changed[1::7]
            after, _ = critics.get_values(changed, hidden, masks)
        keep = [i for i in range(14) if i % 7 != 1]
        torch.testing.assert_close(before[keep], after[keep], rtol=0, atol=0)
        buffer = OnPolicyCriticBufferFP(args, env.share_observation_space[0], 7)
        buffer.share_obs[:] = np.asarray(obs)
        buffer.rewards[:] = -np.arange(1, 8, dtype=np.float32)[None, None, :, None]
        critics.compute_returns(buffer)
        original = buffer.returns.copy()
        buffer.rewards[:, :, 1] *= 10
        critics.compute_returns(buffer)
        np.testing.assert_array_equal(original[:, :, [0, 2, 3, 4, 5, 6]], buffer.returns[:, :, [0, 2, 3, 4, 5, 6]])
        assert not np.array_equal(original[:, :, 1], buffer.returns[:, :, 1])
        # 验证训练调度只传递各自 buffer/norm，不调用真实优化步骤。
        actors = []
        for i in range(7):
            actors.append(SimpleNamespace(train=lambda local, advantages, mode, i=i: {'agent': i}))
        runner = OnPolicyIndependentRunner.__new__(OnPolicyIndependentRunner)
        runner.actor = actors
        runner.actor_buffer = list(range(7))
        runner.critic = critics
        runner.critic_buffer = buffer
        received = []

        def record(member, local, norm):
            i = critics.members.index(member)
            assert local is critics.buffers[i] and norm is critics.normalizers[i]
            received.append(i)
            return {'value_loss': 0.0}

        with patch('harl.algorithms.critics.v_critic.VCritic.train', record):
            info, _ = runner.train()
        assert [item['agent'] for item in info] == list(range(7))
        assert received == list(range(7))
        path = tmp_path / 'critics.pt'
        torch.save(critics.critic.state_dict(), path)
        restored = IndependentCritics(args, env.share_observation_space[0], 7, torch.device('cpu'))
        restored.critic.load_state_dict(torch.load(path, weights_only=True))
        for key, value in critics.critic.state_dict().items():
            torch.testing.assert_close(value, restored.critic.state_dict()[key])
    finally:
        env.close()


def test_entrypoint_bootstrap_without_training(tmp_path: Path) -> None:
    cfg = IngolstadtDTDEConfig()
    cfg.env_cfg.num_seconds = 40
    cfg.env_cfg.__post_init__()
    cfg.env_cfg.trajectory_dir = None
    cfg.train_algo_cfg.train.n_rollout_threads = 1
    cfg.train_algo_cfg.train.episode_length = 4
    cfg.train_algo_cfg.device.cuda = False
    cfg.train_algo_cfg.eval.use_eval = False
    entry = DTDETrainEntrypoint(cast(Any, cfg).to_experiment())
    entry._new_arch_results_dir = tmp_path
    entry._new_arch_logs_dir = tmp_path / 'logs'
    try:
        wrapper = entry._build_runner('train')
        runner = wrapper.bootstrap()
        assert isinstance(runner.critic, IndependentCritics)
        assert len({id(a.actor_optimizer) for a in runner.actor}) == 7
        runner.warmup()
        with torch.no_grad():
            values, actions, _, _, _ = runner.collect(0)
        assert values.shape == (1, 7, 1)
        assert actions.shape == (1, 7, 1)
        assert runner.value_normalizer is None
    finally:
        entry._cleanup()
