## 重构目标
消除 `core/` 目录的职责混乱，建立清晰的 runtime/configs/env/debug/ext 五层架构。

## 新目录结构

```
mmarl/framework/
├── runtime/                    # 运行时引擎层
│   ├── entrypoints/            # 所有入口点
│   │   ├── base.py             # entrypoint_base.py
│   │   ├── train.py
│   │   ├── eval.py
│   │   ├── render.py
│   │   ├── sweep.py
│   │   └── debug.py            # 合并 debug_entrypoint + debug_session_entrypoint
│   ├── env_runner.py           # customized_env.py (改名)
│   └── plugins/                # 运行时支撑插件
│       ├── snapshot.py
│       ├── checkpoint.py
│       ├── paths/              # path_manager + path_utils
│       ├── render/
│       └── visualization/
│
├── configs/                    # 配置层
│   ├── base.py                 # configs.py
│   ├── hydra.py                # hydra_config.py
│   ├── ids.py                  # env_id.py + algo_id.py (合并)
│   └── algo/                   # algo_configs.py 拆分
│
├── env/                        # 环境抽象层
│   ├── core/                   # 核心抽象
│   │   ├── base.py             # base_mmarl_env_interface.py
│   │   ├── enhanced.py         # enhanced_env.py
│   │   └── factory.py          # interface_factory.py
│   └── plugins/                # 环境插件系统
│       ├── events/
│       ├── metrics/
│       ├── playbooks/
│       └── summaries/
│
├── debug/                      # 调试系统 (独立顶层)
│   ├── handler.py
│   ├── context.py
│   └── session.py
│
└── ext/                        # 扩展机制层
    └── override.py
```

## 关键变更说明

1. **删除 `core/` 目录**：职责分散到 runtime/configs/env/debug/ext
2. **合并 ids**: env_id.py + algo_id.py → configs/ids.py
3. **transient 组件**: 移到 `runtime/plugins/transient/`（通用实验组件）
4. **debug 系统**: 独立为顶层目录，与 runtime 同级
5. **customized_env.py**: 改名为 `runtime/env_runner.py`（职责更清晰）

## 迁移策略

**阶段1**: 建立新结构，复制文件，保持旧文件
**阶段2**: 在 core/ 下创建兼容性 shim，发出 DeprecationWarning
**阶段3**: 完全删除 core/

## 需要用户确认的问题

1. transient 组件放在 `runtime/plugins/transient/` 是否合适？
2. debug 系统独立为顶层目录是否合适？
3. 是否保留 `envs/` 目录（multiwalker/mapdn/sumo/overcooked）不变？