"""在禁用 Python 参照模块导入的进程中执行所有 C++ 后端。"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_no_python_backend_bridge():
    program = """
import sys
import importlib.abc
class BlockOracle(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path,target=None):
        if fullname.startswith(('openmodelica_vsg','scipy','fmpy')):
            raise RuntimeError('运行期间加载了 Python 仿真后端: '+fullname)
sys.meta_path.insert(0,BlockOracle())
sys.path.insert(0,sys.argv[1])
import envpool,numpy as np
for task in envpool.list_all_envs():
    e=envpool.make_gymnasium(task,num_envs=1,num_threads=1,horizon_s=.02)
    obs,info=e.reset()
    for _ in range(3):
        obs,r,t,tr,info=e.step(np.zeros((1,*e.action_space.shape)))
        assert not info['solver_error'].any()
    e.close()
print('全部后端无需 Python 仿真运行时')
"""
    result = subprocess.run(
        [sys.executable, "-c", program, str(ROOT / "vendor/envpool")],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
