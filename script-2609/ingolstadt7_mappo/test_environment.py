"""真实 SUMO：异构槽位、动作掩码、完整轨迹和终止时刻。"""

from pathlib import Path

import numpy as np
import pytest

from mmarl_custom.customized_envs.sumo_ingolstadt.exp_config import IngolstadtEnvConfig
from mmarl_custom.customized_envs.sumo_ingolstadt.overrides.interface import IngolstadtLibraryEnv


def test_heterogeneous_episode(tmp_path: Path) -> None:
    env = IngolstadtLibraryEnv(IngolstadtEnvConfig(num_seconds=40, trajectory_dir=str(tmp_path)))
    try:
        obs, state, masks = env.reset()
        assert np.asarray(obs).shape == (7, 47)
        assert np.asarray(state).shape == (7, 329)
        assert [int(mask.sum()) for mask in masks] == env.phase_count
        assert sorted(env.phase_count) == [2, 3, 3, 3, 3, 3, 3]
        assert all(space.contains(value) for space, value in zip(env.observation_space, obs, strict=True))
        before = env.root.sim_step
        with pytest.raises(ValueError, match='invalid'):
            env.step([env.max_phases] * 7)
        assert env.root.sim_step == before
        for index in range(4):
            obs, state, rewards, done, infos, _ = env.step([index % n for n in env.phase_count])
            assert np.isfinite(obs).all() and np.isfinite(state).all() and np.isfinite(rewards).all()
            assert all(done) == (index == 3)
        assert env.root.sim_step == 57640
        assert all(info['bad_transition'] for info in infos)
        files = list(tmp_path.glob('*.npz'))
        assert len(files) == 1
        data = np.load(files[0])
        assert data['observations'].shape == (5, 7, 47)
        assert data['actions'].shape == (4, 7)
        assert data['queued'].shape == (5, 7)
        np.testing.assert_array_equal(np.diff(data['times']), 10)
    finally:
        env.close()
