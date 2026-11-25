# Override 机制

Override 机制用于在**不修改框架代码**的前提下替换默认实现，符合开闭原则。

## 核心要素

- `@override_candidate(OriginalClass)`：标记候选类。
- `OverrideConfig.configure()`：显式启用注册。
- 双层验证：未标记或不匹配会报错/警告。

## 生命周期

```mermaid
flowchart LR
    A[候选类 @override_candidate] --> B[OverrideConfig.register]
    B --> C[OverrideRegistry 激活映射]
    C --> D[resolve_class/工厂解析]
```

## 推荐用法（简述）

1. 在 `customized_envs/<exp>/overrides/` 定义自定义类。
2. 在 `OverrideConfig` 中显式 `register`。
3. 在 Entrypoint `__init__` 中调用 `configure()`。

## 设计意图

- **显式优于隐式**：不自动替换，避免“看不见的行为变化”。
- **可复现**：overrides 会被快照复制。
- **安全性**：未启用的候选会警告，避免“悬空 override”。
