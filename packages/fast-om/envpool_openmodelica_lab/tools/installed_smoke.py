"""安装后的包验证；不添加源码目录到 Python 搜索路径。"""

import json

import envpool
import numpy as np

records = []
for task in envpool.list_all_envs():
    pool = envpool.make_gymnasium(task, num_envs=2, num_threads=2, horizon_s=0.03)
    obs, info = pool.reset()
    assert np.isfinite(obs).all()
    for _ in range(4):
        obs, r, t, tr, info = pool.step(np.zeros((2, *pool.action_space.shape)))
        assert not info["solver_error"].any()
        assert np.isfinite(obs).all()
    pool._set_scenarios([0], [0.2], [])
    pool.reset(np.array([0], np.int32))
    records.append(
        {"task": task, "obs_shape": list(obs.shape), "extension_package": envpool.__file__}
    )
    pool.close()
print(json.dumps(records, ensure_ascii=False, indent=2))
