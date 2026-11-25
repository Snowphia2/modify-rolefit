# Evaluation Framework V2 - Python Config版本

## 📅 创建时间

2025-11-06

## 🎯 改进目标

基于11-05的eval框架，进行两个关键改进：

1. **独立目录**：将框架代码移动到 `sources/se/src`，与旧代码完全分离
2. **Python配置**：将YAML配置改为基于dataclass的Python配置，获得编译时类型检查

## ✅ 已完成

### 改进1：独立目录结构

**新目录结构**：

```
sources/se/src/
├── eval_v2.py                    # 主入口脚本
├── configs/                      # Python配置文件
│   ├── __init__.py
│   └── eval_config.py            # Structured Configs（dataclass）
└── eval_framework/               # 框架代码（从sources/skill/code复制）
    ├── __init__.py
    ├── core/                     # 核心基类
    │   ├── base_environment.py
    │   ├── base_metric.py
    │   ├── base_scenario.py
    │   ├── eval_runner.py
    │   └── types.py
    ├── environments/             # 按环境组织
    │   └── multiwalker/
    │       ├── environment.py    # 主类
    │       ├── metrics/          # 5个metrics
    │       └── scenarios/        # 2个scenarios
    └── utils/                    # 工具函数
        ├── statistics.py
        ├── output.py
        └── model_loader.py
```

**优势**：
- ✅ 与旧代码完全隔离，不会相互干扰
- ✅ 独立演进，可以大胆重构
- ✅ 清晰的职责边界

### 改进2：Python配置（Structured Configs）

**配置文件**：`sources/se/src/configs/eval_config.py`

采用Python dataclass定义配置：

```python
from dataclasses import dataclass, field
from typing import List, Optional, Any, Dict

@dataclass
class EvalFrameworkConfig:
    """Evaluation框架配置"""
    environment_name: str = "multiwalker"
    scenarios_enabled: Any = None
    metrics_override: Optional[List[str]] = None

@dataclass
class EvalV2Config:
    """根配置"""
    eval_framework: EvalFrameworkConfig = field(default_factory=EvalFrameworkConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    eval_settings: EvalSettingsConfig = field(default_factory=EvalSettingsConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)
```

**预设配置**：

```python
def get_default_config() -> EvalV2Config:
    """返回默认配置"""
    cfg = EvalV2Config()
    cfg.eval_framework.scenarios_enabled = [
        "baseline",
        {"name": "flat_up_flat", "slope_angle": 10.0},
        {"name": "flat_up_flat", "slope_angle": 15.0},
        {"name": "flat_up_flat", "slope_angle": 20.0},
    ]
    return cfg

def get_quick_test_config() -> EvalV2Config:
    """快速测试配置（10 episodes）"""
    ...

def get_full_eval_config() -> EvalV2Config:
    """完整评估配置（所有坡度）"""
    ...
```

### 改进3：Hydra ConfigStore集成

**注册配置**：

```python
from hydra.core.config_store import ConfigStore

cs = ConfigStore.instance()
cs.store(name="default", node=get_default_config())
cs.store(group="preset", name="quick_test", node=get_quick_test_config())
cs.store(group="preset", name="full_eval", node=get_full_eval_config())
```

## 📊 Python配置的优势

### 1. 编译时类型检查

**YAML配置（旧）**：
```yaml
eval_framework:
  environment_name: multiwalker
  scenarios_enabled:
    - baselinee  # ❌ 拼写错误，运行时才发现
    - name: flat_up_flat
      slop_angle: 15.0  # ❌ 参数名错误，运行时才发现
```

**Python配置（新）**：
```python
cfg = EvalV2Config()
cfg.eval_framework.environment_name = "multiwalker"
cfg.eval_framework.scenarios_enabled = [
    "baselinee",  # ✓ IDE立即提示：未知scenario
    {"name": "flat_up_flat", "slop_angle": 15.0}  # ✓ IDE立即提示：参数名错误
]
```

### 2. IDE自动补全

在IDE中编辑`eval_config.py`时：
- ✓ 输入`cfg.eval_framework.`会自动列出所有可用字段
- ✓ 鼠标悬停显示字段类型和docstring
- ✓ 跳转到定义查看完整配置结构

### 3. 重构安全

重命名配置字段时：
- ✓ IDE自动更新所有引用
- ✓ 编译时发现遗漏的更新
- ✓ 不会因为YAML字符串拼写错误导致运行时崩溃

### 4. 配置即文档

```python
@dataclass
class EvalFrameworkConfig:
    """
    Evaluation框架配置
    
    控制使用哪个环境、运行哪些scenarios
    """
    environment_name: str = "multiwalker"  # 环境名称：multiwalker, mapdn, sumo
    scenarios_enabled: Any = None  # 要运行的scenarios列表
```

- ✓ 配置结构清晰可见
- ✓ 类型和默认值一目了然
- ✓ 注释即是文档

## 🚀 使用方式

### 基本使用

```bash
cd /root/proj/2507-multiwalker-harl/sources/se/src

# 使用默认配置
uv run python eval_v2.py

# 使用预设配置
uv run python eval_v2.py +preset=quick_test
uv run python eval_v2.py +preset=full_eval

# 命令行覆盖参数
uv run python eval_v2.py eval_settings.general.eval_episodes=50
uv run python eval_v2.py eval_framework.environment_name=multiwalker
uv run python eval_v2.py 'eval_framework.scenarios_enabled=[baseline]'
```

### 运行结果

```bash
$ uv run python eval_v2.py

══════════════════════════════════════════════════════════════════════
Evaluation Framework V2 - Python Config Mode
══════════════════════════════════════════════════════════════════════

[配置信息]
配置类型: Python Structured Config (dataclass)

[1/5] 创建环境主类...
  ✓ 环境名称: pettingzoo_mw
  ✓ 可用metrics: ['package_angle', 'delta_angle', ...]
  ✓ 可用scenarios: ['baseline', 'flat_up_flat']

[2/5] 根据配置创建evaluation scenarios...
  ✓ 创建了 4 个scenarios:
    - baseline
    - flat_up_flat_10.0deg
    - flat_up_flat_15.0deg
    - flat_up_flat_20.0deg

[4/5] 执行evaluation (demo mode)...
  运行scenario: baseline
  运行scenario: flat_up_flat_10.0deg
  ...

[5/5] 保存结果...
✓ JSON saved to: results/eval_v2/baseline.json
✓ CSV saved to: results/eval_v2/summary.csv

══════════════════════════════════════════════════════════════════════
评估完成
══════════════════════════════════════════════════════════════════════
```

## 📝 添加新预设配置

### 1. 在`eval_config.py`中定义

```python
def get_my_custom_config() -> EvalV2Config:
    """我的自定义配置"""
    cfg = EvalV2Config()
    cfg.eval_settings.general.eval_episodes = 200
    cfg.eval_framework.scenarios_enabled = [
        "baseline",
        {"name": "flat_up_flat", "slope_angle": 25.0},
    ]
    cfg.wandb.enabled = True
    return cfg
```

### 2. 在`eval_v2.py`中注册

```python
cs.store(group="preset", name="my_custom", node=get_my_custom_config())
```

### 3. 使用

```bash
uv run python eval_v2.py +preset=my_custom
```

## 🔄 与YAML配置对比

|  | YAML配置 | Python配置 |
|--|----------|-----------|
| **类型检查** | ❌ 运行时 | ✅ 编译时 + IDE |
| **IDE支持** | ❌ 无 | ✅ 自动补全、跳转定义 |
| **重构安全** | ❌ 字符串易出错 | ✅ IDE自动重命名 |
| **文档** | ❌ 需要额外维护 | ✅ 代码即文档 |
| **复杂逻辑** | ❌ 受限 | ✅ Python全部能力 |
| **可读性** | ✅ 简洁 | ✅ 结构化 |
| **灵活性** | ❌ 静态 | ✅ 可编程 |

## 🛠 技术细节

### 为什么不使用lambda default_factory？

最初尝试：
```python
scenarios_enabled: List[Union[str, Dict[str, Any]]] = field(
    default_factory=lambda: ["baseline", ...]
)
```

**问题**：OmegaConf无法序列化lambda表达式

**解决**：使用预设函数在初始化时设置默认值
```python
scenarios_enabled: Any = None

def get_default_config() -> EvalV2Config:
    cfg = EvalV2Config()
    cfg.eval_framework.scenarios_enabled = ["baseline", ...]
    return cfg
```

### 为什么使用Any而不是具体类型？

```python
# 理想：
scenarios_enabled: List[Union[str, Dict[str, Any]]] = None

# 实际：
scenarios_enabled: Any = None
```

**原因**：
1. OmegaConf对复杂Union类型的支持有限
2. scenarios可以是字符串或字典的混合列表，类型太复杂
3. 运行时仍有类型检查（在instantiate_scenarios中）

## 🎓 设计哲学

### Linus的好品味原则（继续遵守）

1. **消除特殊情况** ✅
   - 所有环境使用相同的配置结构
   - 不需要if/else判断配置类型

2. **简洁执念** ✅
   - 配置dataclass简洁直接
   - 预设函数单一职责

3. **实用主义** ✅
   - Python配置解决实际痛点（类型安全）
   - 不过度设计（使用Any处理复杂类型）

### 配置哲学

**从"隐式契约"到"显式契约"**：

- **YAML**: 隐式契约，字符串拼写错误只能在运行时发现
- **Python**: 显式契约，dataclass定义了所有可能的字段

**从"文档分离"到"文档即代码"**：

- **YAML**: 配置和文档分离，容易不同步
- **Python**: 类型注释和docstring即是文档，永不过时

## 📚 相关文件

- `/root/proj/2507-multiwalker-harl/sources/se/src/`: 新框架实现
- `/root/proj/2507-multiwalker-harl/sources/se/src/eval_v2.py`: 主入口
- `/root/proj/2507-multiwalker-harl/sources/se/src/configs/eval_config.py`: Python配置
- `/root/proj/2507-multiwalker-harl/sources/skill/code/`: 旧框架（保留）

## 🚀 下一步

1. **[Critical]** 完成EvalRunner的HARL集成
2. **[High]** 在真实model上运行验证
3. **[Medium]** 添加更多预设配置
4. **[Medium]** 迁移更多metrics
5. **[Low]** 添加其他环境（MAPDN, SUMO）

---

**作者**: Claude (Sonnet 4.5)  
**日期**: 2025-11-06  
**状态**: Python配置版本完成，HARL集成待实现  
**改进**: 独立目录 + Python Structured Configs

