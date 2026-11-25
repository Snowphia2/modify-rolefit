# 核心总览

MMARL 是多智能体强化学习的脚本化场景实验框架，核心目标是：**把场景变化变成可编排的“脚本”，并让实验可复现**。

## 两个包的边界

- `packages/MMARL/`：稳定的框架层（抽象、Hook、快照、运行入口、环境接口）。
- `packages/MMARL_custom/`：实验层（CustomizedEnv、配置、Override）。

设计意图：框架升级不影响实验，实验快速迭代不污染框架。

## 关键设计理念

- 消除特殊情况：通过统一 Hook 管理，空列表自然跳过。
- 配置即代码：强类型 dataclass，边界处才转 dict。
- 解耦设计：Metric 直接读取 `root_env` 数据。
- 开闭原则：Override 扩展，不修改框架核心。
- 可复现性：快照自动生成，配置与代码同步存档。

## 总体结构示意

```text
MMARL（框架层）
  ├── core/                 抽象与运行
  ├── env/                  Hook 插件体系
  └── envs/                 具体环境实现

MMARL_custom（实验层）
  └── customized_envs/      每个实验一个类
```

## 运行入口（概念）

- 入口在 `BaseCustomizedEnv.run(cfg)`，由它完成：
  - 配置转换
  - 入口点选择
  - 快照创建
  - 结果目录推断

进一步细节见：
- `docs/core/customized_env.md`
- `docs/core/snapshot_and_paths.md`
- `docs/core/config_and_flow.md`
