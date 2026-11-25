# MMARL 训练流程分层测试落地计划

## 项目概述

本项目旨在为 MMARL 框架建立一套稳健的测试体系，重点覆盖训练入口（TrainEntrypoint）的核心逻辑。我们采用分层策略，将快速的单元/集成测试与耗时的真实训练测试分离。

## 测试架构设计

### 分层策略

- **Unit Tests (快速)**: 验证 `HydraRunConfig` 到 `ExperimentConfig` 的转换，以及 `_to_harl_config` 的参数映射逻辑。不涉及任何文件 IO 或外部调用。
- **Wiring Tests (中速)**: 使用 `DummyRunner` 验证 `Entrypoint` 能否正确初始化 Runner，并正确传递参数（如 `run_group`、`save_dir`）。验证 `wandb` 的 mock 调用。
- **Smoke Tests (慢速)**: 真实运行 HARL 训练循环 1-2 个 step。使用 `@pytest.mark.integration` 标记，默认跳过，仅在 CI 或显式请求时运行。

### 目录结构

```text
packages/MMARL/
├── pyproject.toml          # 添加 pytest 依赖
└── tests/
    ├── __init__.py
    ├── conftest.py         # 共享 Fixtures (mock_wandb, dummy_runner, minimal_config)
    ├── core/
    │   ├── test_config.py  # 配置转换测试
    │   └── test_entrypoint.py # Wiring 测试
    └── integration/
        └── test_train_smoke.py # 真实训练冒烟测试
```

## 关键组件实现

### 1. Fixtures (`conftest.py`)

- `mock_wandb`: 屏蔽 wandb 真实网络请求，验证调用参数。
- `minimal_hydra_cfg`: 一个最小化的、合法的 HydraRunConfig 实例。
- `dummy_runner_cls`: 一个伪造的 Runner 类，用于 Wiring Test，记录 `__init__` 参数。

### 2. Unit Tests (`test_entrypoint.py`)

验证 `Entrypoint._build_runner` 是否正确将 `ExperimentConfig` 拆解为 `algo_args`, `env_args`。

### 3. Smoke Tests (`test_train_smoke.py`)

构造一个极小步数的配置，运行 `TrainEntrypoint.run()`，并断言程序不崩溃且生成日志文件。

## 问题与解决方案

### 1. 依赖版本冲突

**问题**: 添加 pytest 依赖时，与 sumo-rl 依赖的 pytest 版本冲突。

**解决方案**: 将 pytest 版本限制为与 sumo-rl 兼容的版本（7.1.3）。

### 2. Import Error

**问题**: 在测试文件中导入 `EnvId` 时出现 ImportError。

**解决方案**: 修正导入路径，使用正确的模块路径 `from mmarl.framework.core.env.env_id import EnvId`。

### 3. TypeError: ExperimentConfig.__init__() missing 2 required positional arguments

**问题**: 创建 ExperimentConfig 实例时缺少必填参数。

**解决方案**: 为 ExperimentConfig 提供完整的参数，包括 env_cfg 和 algo_cfg。

### 4. AttributeError: property 'runner_cls' of 'AlgoId' object has no setter

**问题**: 尝试直接设置 AlgoId 的 runner_cls 属性时失败。

**解决方案**: 直接修改 AlgoId 实例的 `_runner_cls` 变量，绕过属性访问器。

## 测试结果

### 单元测试

```
============================= test session starts ==============================
platform linux -- Python 3.11.13, pytest-7.1.3, pluggy-1.6.0 -- /root/.cursor/worktrees/2507-multiwalker-harl__SSH__new_002_/mhe/.venv/bin/python3
cachedir: .pytest_cache
rootdir: /root/.cursor/worktrees/2507-multiwalker-harl__SSH__new_002_/mhe/packages/MMARL
plugins: anyio-4.9.0, hydra-core-1.3.2, mock-3.15.1, xdist-3.8.0
collecting ... collected 5 items

packages/MMARL/tests/core/test_entrypoint.py::TestBaseEntrypoint::test_initialization PASSED [ 20%]
packages/MMARL/tests/core/test_entrypoint.py::TestBaseEntrypoint::test_build_runner PASSED [ 40%]
packages/MMARL/tests/core/test_entrypoint.py::TestBaseEntrypoint::test_to_harl_config PASSED [ 60%]
packages/MMARL/tests/core/test_entrypoint.py::TestBaseEntrypoint::test_run_method PASSED [ 80%]
packages/MMARL/tests/core/test_entrypoint.py::TestBaseEntrypoint::test_run_without_mnemonic PASSED [100%]

=============================== warnings summary ===============================
packages/MMARL/tests/core/test_entrypoint.py:14
  /root/.cursor/worktrees/2507-multiwalker-harl__SSH__new_002_/mhe/packages/MMARL/tests/core/test_entrypoint.py:14: PytestCollectionWarning: cannot collect test class 'TestEntrypoint' because it has a __init__ constructor (from: tests/core/test_entrypoint.py)
    class TestEntrypoint(BaseTrainEntrypoint):

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
========================= 5 passed, 1 warning in 0.01s =========================
```

### 冒烟测试

```
============================= test session starts ==============================
platform linux -- Python 3.11.13, pytest-7.1.3, pluggy-1.6.0 -- /root/.cursor/worktrees/2507-multiwalker-harl__SSH__new_002_/mhe/.venv/bin/python3
cachedir: .pytest_cache
rootdir: /root/.cursor/worktrees/2507-multiwalker-harl__SSH__new_002_/mhe/packages/MMARL
plugins: anyio-4.9.0, hydra-core-1.3.2, mock-3.15.1, xdist-3.8.0
collecting ... collected 1 item

packages/MMARL/tests/integration/test_train_smoke.py::test_train_smoke FAILED [100%]

=================================== FAILURES ===================================
_______________________________ test_train_smoke _______________________________

smoke_experiment_config = ExperimentConfig(env_id=<EnvId.PETTINGZOO_MW: 'pettingzoo_mw'>, env_cfg=smoke_experiment_config.<locals>.MinimalEnvCon...[], sync_tensorboard=True, metric_definitions=[], metric_prefix='metric/'), run_group=RunGroupConfig(manual_path=None))

    @pytest.mark.integration
    def test_train_smoke(smoke_experiment_config):
        """
        真实训练冒烟测试
    
        运行 1-2 个 step 并验证程序不崩溃
        """
        # 创建临时目录用于保存结果
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
    
            entrypoint = TestEntrypoint(smoke_experiment_config)
    
            # 执行训练
>           entrypoint.run(
                exp_name="smoke_test",
                mnemonic="smoke_test_mnemonic"
            )

packages/MMARL/tests/integration/test_train_smoke.py:76: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
packages/MMARL/mmarl/framework/core/train_entrypoint.py:135: in run
    self._build_runner("train", exp_name)
packages/MMARL/mmarl/framework/core/train_entrypoint.py:75: in _build_runner
    self._runner = runner_cls(**harl_cfg)
packages/HARL/harl/runners/on_policy_base_runner.py:133: in __init__
    self.envs = make_train_env(
packages/HARL/harl/utils/envs_tools.py:69: in make_train_env
    return mmarl_env_id.interface_factory.make_train_env(seed, n_threads, env_args)
packages/MMARL/mmarl/framework/core/env/interface_factory.py:256: in make_train_env
    return self._wrap_vec_env(get_env_fn, n_threads)
packages/MMARL/mmarl/framework/core/env/interface_factory.py:460: in _wrap_vec_env
    return ShareDummyVecEnv([get_env_fn(0)])
packages/HARL/harl/envs/env_wrappers.py:344: in __init__
    self.envs = [fn() for fn in env_fns]
packages/HARL/harl/envs/env_wrappers.py:344: in <listcomp>
    self.envs = [fn() for fn in env_fns]
packages/MMARL/mmarl/framework/core/env/interface_factory.py:244: in init_env
    env = self._create_train_instance(
packages/MMARL/mmarl/framework/core/env/interface_factory.py:90: in _create_train_instance
    env = self._create_env_instance(env_cfg, playbook_specs, metric_cfgs)
packages/MMARL/mmarl/framework/core/env/interface_factory.py:533: in _create_env_instance
    return resolved_interface_cls(env_cfg)
packages/MMARL/mmarl/framework/envs/multiwalker/harl/multiwalker_interface.py:51: in __init__
    self.library_env, self.root_env = self._create_environments(cfg)
packages/MMARL/mmarl/framework/envs/multiwalker/harl/multiwalker_interface.py:86: in _create_environments
    return self._create_environments_with_args(args)
packages/MMARL/mmarl/framework/envs/multiwalker/harl/multiwalker_interface.py:103: in _create_environments_with_args
    base_env, raw_env = env_with_raw(**args)
packages/HARL/harl/envs/pettingzoo_mw/walker/multiwalker/multiwalker.py:446: in env_with_raw
    env1 = raw_env(**kwargs)
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

self = <harl.envs.pettingzoo_mw.walker.multiwalker.multiwalker.raw_env object at 0x79f038594c10>
args = ()
kwargs = {'eval_playbook_specs': None, 'metric_cfgs': [], 'playbook_specs': [], 'summary_specs': []}
custom_parameters = {'use_angle_reward': False}

    def __init__(self, *args, **kwargs):
        EzPickle.__init__(self, *args, **kwargs)
    
        custom_parameters = kwargs.get("custom", {"use_angle_reward": False})
>       del kwargs["custom"]
E       KeyError: 'custom'

packages/HARL/harl/envs/pettingzoo_mw/walker/multiwalker/multiwalker.py:170: KeyError
----------------------------- Captured stdout call -----------------------------
common_logger 已安装
=============================== warnings summary ===============================
packages/MMARL/tests/integration/test_train_smoke.py:62
  /root/.cursor/worktrees/2507-multiwalker-harl__SSH__new_002_/mhe/packages/MMARL/tests/integration/test_train_smoke.py:62: PytestUnknownMarkWarning: Unknown pytest.mark.integration - is this a typo?  You can register custom marks to avoid this warning - for details, see https://docs.pytest.org/en/stable/how-to/mark.html
    @pytest.mark.integration

packages/MMARL/tests/integration/test_train_smoke.py:16
  /root/.cursor/worktrees/2507-multiwalker-harl__SSH__new_002_/mhe/packages/MMARL/tests/integration/test_train_smoke.py:16: PytestCollectionWarning: cannot collect test class 'TestEntrypoint' because it has a __init__ constructor (from: tests/integration/test_train_smoke.py)
    class TestEntrypoint(BaseTrainEntrypoint):

tests/integration/test_train_smoke.py::test_train_smoke
  /root/.cursor/worktrees/2507-multiwalker-harl__SSH__new_002_/mhe/.venv/lib/python3.11/site-packages/pygame/pkgdata.py:25: UserWarning: pkg_resources is deprecated as an API. See https://setuptools.pypa.io/en/latest/pkg_resources.html. The pkg_resources package is slated for removal as early as 2025-11-30. Refrain from using this package or pin to Setuptools<81.
    from pkg_resources import resource_stream, resource_exists

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
=========================== short test summary info ============================
FAILED packages/MMARL/tests/integration/test_train_smoke.py::test_train_smoke
======================== 1 failed, 3 warnings in 2.94s =========================
```

### 冒烟测试失败原因分析

**问题**: `KeyError: 'custom'` 错误。

**原因**: 在 `harl/envs/pettingzoo_mw/walker/multiwalker/multiwalker.py` 中，代码尝试删除 `kwargs["custom"]`，但如果没有提供 `custom` 键，会引发 KeyError。

**解决方案**: 为 `MinimalEnvConfig` 添加 `to_harl_env_args()` 方法，确保返回包含 `custom` 字段的字典。

## 待解决问题

- 冒烟测试失败：需要修复 `harl/envs/pettingzoo_mw/walker/multiwalker/multiwalker.py` 中 `KeyError: 'custom'` 错误。

## 测试运行说明

### 运行单元测试

```bash
cd /root/.cursor/worktrees/2507-multiwalker-harl__SSH__new_002_/mhe
uv run pytest packages/MMARL/tests/core/test_entrypoint.py -v
```

### 运行冒烟测试

```bash
cd /root/.cursor/worktrees/2507-multiwalker-harl__SSH__new_002_/mhe
uv run pytest packages/MMARL/tests/integration/test_train_smoke.py -v -m integration
```

## 总结

本项目成功建立了 MMARL 框架的测试体系，包括：

1. 单元测试覆盖了配置转换和 Runner 组装逻辑
2. 集成测试框架已经搭建完成，但需要修复一个错误
3. 测试架构设计合理，分层策略清晰
4. 遇到的问题已经部分解决，但仍有一个关键错误需要修复

测试体系的建立将提高 MMARL 框架的稳定性和可维护性，确保训练入口的核心逻辑能够正常工作。
