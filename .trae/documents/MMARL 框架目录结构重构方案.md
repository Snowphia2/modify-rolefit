# MMARL 框架目录结构重构方案

## 问题分析

当前 `mmarl/framework` 目录结构存在以下问题：

1. **职责不清**：`core/` 目录下混合了 runtime engine、配置、环境插件等多种职责
2. **层次混乱**：直接在 `core/` 下放置了大量文件，缺少清晰的分类
3. **命名不直观**：某些目录和文件的命名无法直接反映其功能
4. **组织逻辑不明确**：没有按照 runtime engine、configs、env 等核心概念进行组织

## 重构方案

### 新的目录结构

```text
mmarl/framework/
├── runtime/
│   ├── entrypoints/
│   │   ├── __init__.py
│   │   ├── base.py            # BaseEntrypoint
│   │   ├── train.py           # TrainEntrypoint
│   │   ├── eval.py            # EvalEntrypoint
│   │   ├── render.py          # RenderEntrypoint
│   │   ├── debug.py           # DebugEntrypoint
│   │   ├── debug_session.py   # DebugSessionEntrypoint
│   │   └── sweep.py           # SweepEntrypoint
│   └── plugins/
│       ├── core/
│       │   ├── __init__.py
│       │   ├── path.py        # PathManager + PathUtils
│       │   ├── checkpoint.py  # CheckpointResolver
│       │   └── snapshot.py    # SnapshotManager
│       ├── render/
│       │   ├── __init__.py
│       │   └── collector.py   # BaseRenderCollector
│       ├── visualization/
│       │   ├── __init__.py
│       │   ├── steady_state.py
│       │   └── time_series.py
│       └── debug/
│           ├── __init__.py
│           ├── base_handler.py
│           ├── context.py
│           └── session.py
├── configs/
│   ├── __init__.py
│   ├── base.py                # Configs 基类
│   ├── algo.py                # AlgoConfigs
│   ├── hydra.py               # HydraRunConfig
│   ├── env_id.py              # EnvId
│   └── algo_id.py             # AlgoId
├── env/
│   ├── base/
│   │   ├── __init__.py
│   │   ├── interface.py       # BaseMMARLEnvInterface
│   │   ├── enhanced.py        # EnhancedMMARLEnv
│   │   └── factory.py         # InterfaceFactory
│   ├── plugins/
│   │   ├── __init__.py
│   │   ├── event/
│   │   │   ├── __init__.py
│   │   │   └── base.py        # BaseEvent
│   │   ├── metric/
│   │   │   ├── __init__.py
│   │   │   ├── base.py        # BaseMetric
│   │   │   ├── grouped.py     # GroupedAdapter
│   │   │   ├── statistics.py  # Statistics
│   │   │   └── time_series.py # TimeSeriesMetric
│   │   ├── playbook/
│   │   │   ├── __init__.py
│   │   │   └── base.py        # BasePlaybook
│   │   ├── summary/
│   │   │   ├── __init__.py
│   │   │   └── base.py        # BaseSummary
│   │   ├── transient_detector/
│   │   │   ├── __init__.py
│   │   │   ├── config.py
│   │   │   ├── detector.py
│   │   │   └── reward.py
│   │   └── override.py        # Override 功能
│   └── customized_env.py      # BaseCustomizedEnv
└── envs/                      # 环境实现（保持不变）
    ├── multiwalker/
    ├── mapdn/
    ├── overcooked/
    └── sumo/
```

## 重构要点

1. **职责分离**：
   - `runtime/`：运行时引擎，包含入口点和插件
   - `configs/`：配置相关，包含各种配置类
   - `env/`：环境相关，包含基础环境、插件和 CustomizedEnv

2. **命名优化**：
   - 使用更简洁、直观的文件名
   - 避免冗余的命名（如 `base_xxx.py` → `base.py`）
   - 保持目录名和文件名的一致性

3. **层次清晰**：
   - 最多保持 3 层缩进
   - 每个目录职责单一
   - 文件数量控制在合理范围

4. **用户建议实现**：
   - 将 `components/transient` 移动到 `env/plugins/transient_detector`
   - 保持原有功能不变，仅调整位置和名称

5. **兼容性考虑**：
   - 保持 `envs/` 目录结构不变，避免影响具体环境实现
   - 将 `customized_env.py` 移动到 `env/` 目录下，使其成为环境系统的一部分

6. **移动和重命名文件**：
   - 将 `core/` 下的文件按照新结构移动到相应目录
   - 重命名部分文件以提高可读性
   - 确保所有导入路径正确更新

## 预期效果

- **结构更清晰**：按照功能模块和职责划分目录
- **导航更方便**：开发者可以快速找到需要的文件
- **维护更简单**：每个模块职责单一，减少耦合
- **扩展更容易**：新功能可以按照现有结构轻松添加

## 实施步骤

1. 创建新的目录结构
2. 移动文件到相应目录
3. 重命名文件以符合新的命名规范
4. 更新所有导入路径
5. 运行测试确保功能正常
6. 更新相关文档和配置