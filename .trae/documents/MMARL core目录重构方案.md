## 最终目录结构（基于方案B优化）

```
core/
├── foundation/                    # 基础设施层
│   ├── paths.py                   # 合并 path_manager + path_utils
│   ├── snapshot.py
│   ├── override.py
│   └── checkpoint_resolver.py
│
├── config/                        # 配置层
│   ├── base.py                    # BaseEnvConfig, BaseAlgoConfig
│   ├── algo.py
│   ├── hydra.py
│   └── experiment.py
│
├── runtime/                       # 运行时层
│   ├── customized_env.py
│   └── entrypoints/
│       ├── base.py                # 拆分后的基类
│       ├── train.py
│       ├── eval.py
│       ├── sweep.py
│       ├── debug/                 # debug entrypoint + 组件
│       │   ├── entrypoint.py
│       │   ├── handler.py
│       │   ├── session.py
│       │   └── context.py
│       ├── render/                # render entrypoint + 组件
│       │   ├── entrypoint.py
│       │   └── collector.py
│       └── viz/                   # 可视化（共用）
│           ├── time_series.py
│           └── steady_state.py
│
├── env/                           # 环境抽象层
│   ├── base.py
│   ├── enhanced.py
│   ├── factory.py
│   ├── env_id.py
│   ├── events/
│   ├── metrics/
│   ├── playbooks/
│   └── summaries/
│
└── components/transient/          # 瞬态组件
```

## 主要变更
1. 按层次组织：foundation → config → runtime → env
2. entrypoint 和支撑组件内聚在一起
3. 合并 path_manager + path_utils → foundation/paths.py
4. 拆分 entrypoint_base.py（1600+行）到各模块
5. 重命名部分文件使其更简洁

## 执行步骤
1. 创建新目录结构
2. 移动并重命名文件
3. 更新所有 import 语句
4. 验证无循环依赖