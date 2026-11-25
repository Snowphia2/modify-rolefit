---
name: Config-Entrypoint 解耦重构 v3
overview: 将 config 配置与环境定制（customized_env）解耦，引入 Hydra structured config 机制。核心设计：一个 customized_env = 一个类，config.py 只需调用 CustomizedEnv.run(cfg) 即可。
todos:
  - id: customized-env-base
    content: 创建 BaseCustomizedEnv 母类 + EntrypointBundle + run() 方法
    status: completed
  - id: hydra-config-base
    content: 创建 HydraRunConfig 基类
    status: completed
  - id: snapshot-manager
    content: 创建 SnapshotManager（复制文件 + symlink）
    status: completed
  - id: entrypoint-integrate
    content: 重构 BaseEntrypoint 集成 SnapshotManager
    status: completed
    dependencies:
      - snapshot-manager
  - id: example-customized-env
    content: 迁移 gamma999 为新 CustomizedEnv 结构
    status: completed
    dependencies:
      - customized-env-base
  - id: example-run-config
    content: 创建示例 runs/config.py 验证流程
    status: completed
    dependencies:
      - example-customized-env
      - hydra-config-base
  - id: update-docs
    content: 更新文档和 cursor rules
    status: completed
    dependencies:
      - example-run-config
---

# Config-Entrypoint 解耦重构 v3

## 一、核心设计理念

**一个 customized_env = 一个类，一行调用即可运行**

- mmarl 框架定义 `BaseCustomizedEnv` 母类
- 所有组件（Entrypoints、Config、Overrides）从该类获取
- config.py 只需一行：`Gamma999Env.run(cfg)`

## 二、目录结构

```javascript
new_arch/
├── customized_envs/
│   └── {env_name}/
│       ├── __init__.py           # 导出 CustomizedEnv 类
│       ├── entrypoint.py         # 三个 Entrypoint 类
│       ├── exp_config.py         # 默认 config dataclass
│       └── overrides/
│
├── runs/
│   └── YYMMDD/
│       └── {助记词}/
│           ├── config.py         # Hydra 入口（极简）
│           └── logs/
│               └── {hhmm_SSsss}/           # 如 1530_42158 = 15:30:42.158
│                   └── {train|eval|render}/
│                       └── results/        # -> symlink
│
├── results/
│   └── YYMMDD/
│       └── {hhmm_SSsss}/
│           └── {train|eval|render}/
│               ├── customized_env_snapshot/
│               ├── config_snapshot.py
│               └── result/
│
└── sweeps/
```



## 三、框架核心组件

### 3.1 BaseCustomizedEnv 母类

位置：[packages/MMARL/mmarl/framework/core/customized_env.py](packages/MMARL/mmarl/framework/core/customized_env.py)

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Type, Literal

@dataclass
class EntrypointBundle:
    """Entrypoint 容器"""
    train: Type["BaseTrainEntrypoint"]
    eval: Type["BaseEvalEntrypoint"]
    render: Type["BaseRenderEntrypoint"]

class BaseCustomizedEnv(ABC):
    """
    customized_env 母类
    
    核心职责：
    1. 提供所有组件的统一获取入口
    2. 提供 run() 方法，一行调用即可运行
    """
    
    @classmethod
    @abstractmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        """获取 Entrypoint 容器"""
        pass
    
    @classmethod
    @abstractmethod
    def get_default_config_cls(cls) -> Type["BaseEnvConfig"]:
        """获取默认配置类"""
        pass
    
    @classmethod
    def get_entrypoint(cls, mode: Literal["train", "eval", "render"]):
        """根据 mode 获取对应 Entrypoint"""
        bundle = cls.get_entrypoints()
        return getattr(bundle, mode)
    
    @classmethod
    def run(cls, cfg: "HydraRunConfig") -> None:
        """
        统一运行入口
        
        封装所有逻辑：获取 Entrypoint、转换 Config、执行
        config.py 只需调用此方法即可
        """
        mode = cfg.mode
        entrypoint_cls = cls.get_entrypoint(mode)
        experiment = cfg.to_experiment()
        entrypoint = entrypoint_cls(experiment)
        entrypoint.run()
```



### 3.2 HydraRunConfig 基类

位置：[packages/MMARL/mmarl/framework/core/hydra_config.py](packages/MMARL/mmarl/framework/core/hydra_config.py)

```python
@dataclass
class HydraRunConfig(ABC):
    """Hydra 运行配置基类"""
    mode: str = field(default="train", metadata={"help": "train/eval/render"})
    
    @abstractmethod
    def to_experiment(self) -> "ExperimentConfig":
        """转换为 ExperimentConfig"""
        pass
```



### 3.3 SnapshotManager

位置：[packages/MMARL/mmarl/framework/core/snapshot.py](packages/MMARL/mmarl/framework/core/snapshot.py)职责：

- 创建 customized_env 快照（复制到 results）
- 创建 config 快照（复制到 results）
- 创建 logs -> results 符号链接

## 四、使用示例

### 4.1 customized_envs/gamma999/**init**.py

```python
from mmarl.framework.core.customized_env import BaseCustomizedEnv, EntrypointBundle

class Gamma999Env(BaseCustomizedEnv):
    """gamma999 定制环境"""
    
    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .entrypoint import TrainEntrypoint, EvalEntrypoint, RenderEntrypoint
        return EntrypointBundle(
            train=TrainEntrypoint,
            eval=EvalEntrypoint,
            render=RenderEntrypoint,
        )
    
    @classmethod
    def get_default_config_cls(cls):
        from .exp_config import Gamma999Config
        return Gamma999Config
```



### 4.2 runs/251225/baseline/config.py（极简）

```python
from dataclasses import dataclass
import hydra
from hydra.core.config_store import ConfigStore
from sources.new_arch.customized_envs.gamma999 import Gamma999Env

@dataclass
class RunConfig(Gamma999Env.get_default_config_cls()):
    """本次运行配置：覆盖参数"""
    mode: str = "train"
    gamma: float = 0.999

cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)

@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    Gamma999Env.run(cfg)  # 一行搞定

if __name__ == "__main__":
    main()
```



## 五、启动方式

```bash
# 训练
uv run -m sources.new_arch.runs.251225.baseline.config mode=train

# 评估
uv run -m sources.new_arch.runs.251225.baseline.config mode=eval

# 覆盖参数
uv run -m sources.new_arch.runs.251225.baseline.config mode=train gamma=0.99
```



## 六、实现步骤

1. 创建框架核心组件

- `BaseCustomizedEnv` + `EntrypointBundle` + `run()` 方法
- `HydraRunConfig` 基类
- `SnapshotManager`

2. 重构 BaseEntrypoint 集成 SnapshotManager
3. 创建示例 customized_env（迁移 gamma999）