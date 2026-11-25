# 可扩展 Evaluation 框架设计方案（v2 - 主类模式）

## 架构概览

采用**四层分离 + 主类模式**：

```
┌─────────────────────────────────────┐
│  评估脚本层 (eval_v2.py)            │  ← Python脚本
├─────────────────────────────────────┤
│  Environment主类                    │  ← 每个环境的入口和协调者（NEW!）
│  (MultiWalkerEnvironment...)       │     管理该环境的所有metrics/scenarios
├─────────────────────────────────────┤
│  Scenario层 + Metric层              │  ← 环境特定的实现
├─────────────────────────────────────┤
│  EvalRunner（执行引擎）             │  ← 统一的evaluation引擎
└─────────────────────────────────────┘
```

## 目录结构（主类模式 + 按环境组织）

```
sources/skill/code/
├── eval_framework/
│   ├── __init__.py
│   │
│   ├── core/                         # 核心框架（环境无关）
│   │   ├── __init__.py
│   │   ├── base_environment.py       # Environment基类（NEW!）
│   │   ├── base_metric.py            # Metric基类
│   │   ├── base_scenario.py          # Scenario基类
│   │   ├── eval_runner.py            # 统一evaluation引擎
│   │   └── types.py                  # 类型定义
│   │
│   ├── environments/                 # 按环境组织
│   │   ├── __init__.py
│   │   │
│   │   ├── multiwalker/              # MultiWalker环境
│   │   │   ├── __init__.py
│   │   │   ├── environment.py        # MultiWalkerEnvironment主类（入口！）
│   │   │   ├── metrics/
│   │   │   │   ├── __init__.py
│   │   │   │   ├── package_angle.py
│   │   │   │   ├── delta_angle.py
│   │   │   │   ├── package_position.py
│   │   │   │   ├── early_termination.py
│   │   │   │   └── velocity_deviation.py
│   │   │   └── scenarios/
│   │   │       ├── __init__.py
│   │   │       ├── baseline.py
│   │   │       ├── flat_up_flat.py
│   │   │       └── disturbed.py
│   │   │
│   │   ├── mapdn/                    # MAPDN环境
│   │   │   ├── __init__.py
│   │   │   ├── environment.py        # MAPDNEnvironment主类
│   │   │   ├── metrics/
│   │   │   │   └── ...
│   │   │   └── scenarios/
│   │   │       └── ...
│   │   │
│   │   └── sumo/                     # SUMO环境
│   │       ├── __init__.py
│   │       ├── environment.py        # SumoEnvironment主类
│   │       ├── metrics/
│   │       │   └── ...
│   │       └── scenarios/
│   │           └── ...
│   │
│   └── utils/                        # 通用工具
│       ├── __init__.py
│       ├── model_loader.py
│       ├── output.py
│       └── statistics.py
│
├── eval.py                           # 旧eval（保持兼容）
└── eval_v2.py                        # 新eval入口
```

## 核心设计原则（高内聚低耦合）

### 设计哲学：避免大锅乱炖

科研代码最容易陷入的陷阱：

- ❌ 一个类干多件事
- ❌ 跨层级直接调用
- ❌ 全局状态和副作用
- ❌ 循环依赖

我们的对策：

- ✅ **单一职责**：每个类只做一件事
- ✅ **依赖注入**：通过构造函数传入依赖，而非全局 import
- ✅ **接口隔离**：小而精的抽象接口
- ✅ **明确边界**：每层只依赖下一层，不跨层

### 依赖关系图（严格单向）

```
eval_v2.py（脚本层）
    ↓ 依赖
MultiWalkerEnvironment（环境主类）
    ↓ 依赖
Metrics + Scenarios（具体实现）
    ↓ 依赖
BaseMetric + BaseScenario（基类）
    ↓ 依赖
StepData + statistics工具（工具层）
```

**严禁**：

- Metric 不能依赖 Scenario
- Scenario 不能依赖 Metric
- 基类不能依赖具体实现
- 工具层不能依赖任何业务逻辑

### 1. Environment 主类模式

每个环境有一个主类作为入口和协调者：

```python
from typing import List, Type, Any, Dict
from eval_framework.core.base_environment import BaseEnvironment
from eval_framework.core.base_metric import BaseMetric
from eval_framework.core.base_scenario import BaseScenario

class MultiWalkerEnvironment(BaseEnvironment):
    """MultiWalker环境的主类

    职责：
    - 提供该环境所有可用的metrics和scenarios
    - 封装环境特定的辅助方法
    - 提供类型安全的env访问接口
    """

    @property
    def env_name(self) -> str:
        return "pettingzoo_mw"

    def get_available_metrics(self) -> Dict[str, Type[BaseMetric]]:
        """返回所有可用的metric类"""
        from .metrics import (
            PackageAngleMetric,
            DeltaAngleMetric,
            PackagePositionMetric,
            EarlyTerminationMetric,
            VelocityDeviationMetric,
        )
        return {
            'package_angle': PackageAngleMetric,
            'delta_angle': DeltaAngleMetric,
            'package_position': PackagePositionMetric,
            'early_termination': EarlyTerminationMetric,
            'velocity_deviation': VelocityDeviationMetric,
        }

    def get_available_scenarios(self) -> Dict[str, Type[BaseScenario]]:
        """返回所有可用的scenario类"""
        from .scenarios import (
            BaselineScenario,
            FlatUpFlatScenario,
            DisturbedScenario,
        )
        return {
            'baseline': BaselineScenario,
            'flat_up_flat': FlatUpFlatScenario,
            'disturbed': DisturbedScenario,
        }

    def extract_package_angle(self, raw_env: Any) -> float:
        """环境特定的辅助方法：提取包裹角度

        这种方法封装了如何从底层env提取数据的知识
        """
        import numpy as np
        if hasattr(raw_env, 'multiwalker_env'):
            angle_rad = raw_env.multiwalker_env.package.angle
            return float(angle_rad / np.pi * 180)
        raise ValueError("Invalid environment object")
```

### 2. 严格类型注释

**所有代码必须有完整类型注释**：

```python
from typing import Dict, List, Any, Optional, Protocol
from typing_extensions import TypedDict
import numpy as np
import numpy.typing as npt

# 使用TypedDict定义结构化数据
class MetricResult(TypedDict):
    mean: float
    std: float
    max: float
    distribution: Dict[str, int]

# 使用Protocol定义接口约束
class HasMultiWalkerEnv(Protocol):
    """类型协议：要求对象有multiwalker_env属性"""
    multiwalker_env: Any

# 完整的类型注释
def compute_statistics(
    values: List[float],
    bins: npt.NDArray[np.float64]
) -> MetricResult:
    """计算统计数据

    Args:
        values: 原始数值列表
        bins: numpy数组，频率分布的bins

    Returns:
        包含统计结果的字典
    """
    return {
        'mean': float(np.mean(values)),
        'std': float(np.std(values)),
        'max': float(np.max(values)),
        'distribution': _compute_dist(values, bins),
    }
```

### 3. 消除 info 依赖 + 实时采集

Metric 通过 Environment 主类的辅助方法提取数据，每 step 实时采集。

## 核心接口设计

### 1. BaseEnvironment（环境基类 - NEW!）

```python
from abc import ABC, abstractmethod
from typing import Dict, Type, Any

class BaseEnvironment(ABC):
    """环境基类

    每个环境必须实现此接口，作为该环境的入口点。
    """

    @property
    @abstractmethod
    def env_name(self) -> str:
        """返回HARL识别的环境名称"""
        pass

    @abstractmethod
    def get_available_metrics(self) -> Dict[str, Type['BaseMetric']]:
        """返回该环境所有可用的metric类

        Returns:
            字典: {metric_name: MetricClass}
        """
        pass

    @abstractmethod
    def get_available_scenarios(self) -> Dict[str, Type['BaseScenario']]:
        """返回该环境所有可用的scenario类

        Returns:
            字典: {scenario_name: ScenarioClass}
        """
        pass
```

### 2. BaseMetric（指标基类）

```python
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from eval_framework.core.types import StepData

class BaseMetric(ABC):
    """指标收集器基类"""

    def __init__(self, name: str) -> None:
        self.name: str = name
        self.reset()

    @abstractmethod
    def on_step(self, step_data: StepData) -> None:
        """每个step被调用，收集数据"""
        pass

    @abstractmethod
    def compute(self) -> Dict[str, Any]:
        """计算最终结果"""
        pass

    def reset(self) -> None:
        """重置内部状态"""
        pass
```

### 3. BaseScenario（场景基类）

```python
from abc import ABC, abstractmethod
from typing import Dict, List, Any

class BaseScenario(ABC):
    """Scenario基类"""

    def __init__(self, name: str) -> None:
        self.name: str = name

    @abstractmethod
    def get_env_config(self) -> Dict[str, Any]:
        """返回环境配置字典"""
        pass

    @abstractmethod
    def get_metric_names(self) -> List[str]:
        """返回需要收集的metric名称列表

        这些名称对应Environment.get_available_metrics()中的key
        """
        pass

    def get_num_episodes(self) -> int:
        """返回需要运行的episode数量"""
        return 100
```

### 4. StepData（数据容器）

```python
from dataclasses import dataclass
from typing import Any, Dict, List
import numpy as np
import numpy.typing as npt

@dataclass
class StepData:
    """单步数据容器"""
    obs: npt.NDArray[np.float32]              # 观测
    share_obs: npt.NDArray[np.float32]        # 共享观测
    rewards: npt.NDArray[np.float64]          # 奖励
    dones: npt.NDArray[np.bool_]              # 终止标志
    infos: List[Dict[str, Any]]               # 信息字典
    raw_env: Any                              # 原始环境对象
    thread_id: int                            # 并行环境的线程ID
```

### 5. EvalRunner（执行引擎）

```python
from typing import Dict, Any
from eval_framework.core.base_environment import BaseEnvironment
from eval_framework.core.base_scenario import BaseScenario

class EvalRunner:
    """统一的evaluation执行引擎"""

    def __init__(
        self,
        environment: BaseEnvironment,
        model_path: str,
        base_config: Any
    ) -> None:
        self.environment: BaseEnvironment = environment
        self.model_path: str = model_path
        self.base_config: Any = base_config

    def run_scenario(
        self,
        scenario: BaseScenario
    ) -> Dict[str, Any]:
        """运行单个scenario"""
        pass
```

## 实现示例

### 示例 1：PackageAngleMetric（带完整类型注释）

```python
from typing import Dict, Any, List
import numpy as np
import numpy.typing as npt
from eval_framework.core.base_metric import BaseMetric
from eval_framework.core.types import StepData

class PackageAngleMetric(BaseMetric):
    """收集包裹角度数据"""

    def __init__(self) -> None:
        super().__init__(name="package_angle")
        self.angles_per_thread: Dict[int, List[float]] = {}
        self.max_angles: Dict[int, float] = {}

    def on_step(self, step_data: StepData) -> None:
        env = step_data.raw_env
        if not hasattr(env, 'multiwalker_env'):
            return

        angle_rad: float = float(env.multiwalker_env.package.angle)
        angle_deg: float = angle_rad / np.pi * 180

        tid: int = step_data.thread_id
        if tid not in self.angles_per_thread:
            self.angles_per_thread[tid] = []
            self.max_angles[tid] = -1e9

        if not step_data.dones[0]:
            self.angles_per_thread[tid].append(angle_deg)
            self.max_angles[tid] = max(self.max_angles[tid], abs(angle_deg))

    def compute(self) -> Dict[str, Any]:
        all_max_angles: List[float] = [
            v for v in self.max_angles.values() if v > -1e8
        ]
        return {
            'max_angle_mean': float(np.mean(all_max_angles)),
            'max_angle_std': float(np.std(all_max_angles)),
            'max_angle_distribution': self._compute_distribution(all_max_angles),
        }

    def _compute_distribution(
        self,
        values: List[float]
    ) -> Dict[str, int]:
        bins: npt.NDArray[np.float64] = np.arange(0, 10, 0.5)
        counts: npt.NDArray[np.int64]
        counts, _ = np.histogram(values, bins)
        return {f">{bins[i]:.1f}": int(counts[i]) for i in range(len(counts))}
```

### 示例 2：FlatUpFlatScenario

```python
from typing import Dict, List, Any
from eval_framework.core.base_scenario import BaseScenario

class FlatUpFlatScenario(BaseScenario):
    """平地-上坡-平地场景"""

    def __init__(
        self,
        slope_angle: float = 15.0,
        slope_length: int = 50
    ) -> None:
        super().__init__(name=f"flat_up_flat_{slope_angle}deg")
        self.slope_angle: float = slope_angle
        self.slope_length: int = slope_length

    def get_env_config(self) -> Dict[str, Any]:
        return {
            'terrain_type': 'flat_up_flat',
            'slope_angle': self.slope_angle,
            'slope_length': self.slope_length,
            'max_cycles': 1000,
            'n_walkers': 3,
        }

    def get_metric_names(self) -> List[str]:
        return [
            'package_angle',
            'delta_angle',
            'package_position',
            'early_termination',
        ]

    def get_num_episodes(self) -> int:
        return 100
```

### 示例 3：评估脚本

```python
from typing import List, Dict, Any
from eval_framework.core.eval_runner import EvalRunner
from eval_framework.environments.multiwalker import MultiWalkerEnvironment
from eval_framework.utils.output import save_json, generate_summary_csv

def main() -> None:
    # 1. 创建环境主类
    mw_env: MultiWalkerEnvironment = MultiWalkerEnvironment()

    # 2. 获取可用的scenarios
    scenario_classes = mw_env.get_available_scenarios()

    # 3. 实例化要运行的scenarios
    scenarios: List[Any] = [
        scenario_classes['baseline'](),
        scenario_classes['flat_up_flat'](slope_angle=10),
        scenario_classes['flat_up_flat'](slope_angle=15),
        scenario_classes['flat_up_flat'](slope_angle=20),
    ]

    # 4. 创建runner
    runner: EvalRunner = EvalRunner(
        environment=mw_env,
        model_path="./results/models/...",
        base_config=config
    )

    # 5. 执行
    all_results: List[Dict[str, Any]] = []
    for scenario in scenarios:
        print(f"Running: {scenario.name}")
        result: Dict[str, Any] = runner.run_scenario(scenario)
        all_results.append({
            'scenario': scenario.name,
            'metrics': result
        })
        save_json(result, f"results/{scenario.name}.json")

    generate_summary_csv(all_results, "results/summary.csv")

if __name__ == '__main__':
    main()
```

## 关键优势

1. **主类入口**：每个环境有明确的入口点，管理所有相关组件
2. **类型安全**：完整的类型注释，IDE 支持和静态检查
3. **零侵入**：不需要修改 env 代码
4. **高内聚**：一个环境的所有代码在一个目录
5. **易扩展**：复制环境模板文件夹即可添加新环境

## 类型检查工具

建议在项目中启用：

```bash
# pyproject.toml
[tool.pyright]
typeCheckingMode = "strict"
reportMissingTypeStubs = false
```

## 复用现有代码（重要！）

### 从 eval.py 迁移的核心统计函数

以下函数设计优秀，直接迁移到 `utils/statistics.py`（添加完整类型注释）：

```python
# 迁移这3个函数
1. frequency_distribution_dicts(data, key_name, start_at, end_at, step)
   - 计算频率分布，支持小数步长
   - 返回 {"key_[0-5]": count, "key_[5-10]": count, ...}

2. frequency_larger_than_dicts(data, key_name, start_at, end_at, step)
   - 计算大于阈值的频率
   - 返回 {"key > 0": count, "key > 5": count, ...}

3. statistics_dicts(data, key_name, choices, freq_distribute_args, freq_larger_than_args)
   - 统一统计接口
   - choices可选: ["cnt", "avg", "sum", "freq_distribute", "freq_larger_than"]
   - 这是核心，所有metrics的compute()应该使用它
```

### 输出格式保持一致

新框架输出结构与 eval.py 一致：

```json
{
    "desc": "[mappo]<hasac>_baseline_original",
    "algo": "mappo",
    "variant": "hasac",
    "scenario": "baseline",
    "total_time": 125.3,
    "total_episodes": 100,
    "terminate_cnt": 12,
    "metrics": {
        "package_angle": {
            "max_angle_avg": 5.2,
            "max_angle_cnt": 100,
            "max_angle_freq_larger_than": {
                "angle > 0": 100,
                "angle > 5": 45
            }
        }
    },
    "full_configs": {...}
}
```

## 实施计划

### Phase 1：核心框架 + 统计函数迁移（3-4 小时）

- 实现所有基类（BaseEnvironment, BaseMetric, BaseScenario, StepData），完整类型注释
- 实现 EvalRunner 基础框架
- **迁移统计函数**： - 将 eval.py 的 3 个统计函数迁移到 utils/statistics.py - 添加完整类型注释和 docstring - 保持函数签名和行为一致
- 实现 model_loader 和 output 工具

### Phase 2：MultiWalker 环境实现（3-4 小时）

- 实现 MultiWalkerEnvironment 主类
- 实现 5 个 metrics（**使用 statistics_dicts 函数**）： - PackageAngleMetric: 使用 freq_larger_than 统计角度分布 - DeltaAngleMetric: 统计角度变化率 - PackagePositionMetric: 统计包裹位置 - EarlyTerminationMetric: 统计提前终止情况 - VelocityDeviationMetric: 统计速度偏差
- 实现 2 个 scenarios（baseline, flat_up_flat）

### Phase 3：验证和调试（2 小时）

- 编写 eval_v2.py 示例脚本
- 在相同 model 和配置下运行新旧 eval
- **对比 JSON 输出**，确保统计数值一致： - 检查 avg/sum/cnt 是否相同 - 检查 freq_distribute 的 bins 是否对齐 - 检查 freq_larger_than 的阈值是否一致
- 修复类型错误和逻辑差异

### Phase 4：文档和模板（1 小时）

- 编写 README：如何添加新环境/metric/scenario
- 提供环境模板文件夹（包含**init**.py, environment.py, metrics/, scenarios/）
- 添加使用示例和最佳实践

**总估时**：9-11 小时的开发工作

## 关键提醒

1. **统计函数是核心**：所有 metrics 的 compute()方法应该使用 statistics_dicts
2. **类型注释是强制**：每个函数、每个类都必须有完整的类型注释
3. **输出格式要一致**：与 eval.py 的输出格式保持完全一致，方便对比验证
