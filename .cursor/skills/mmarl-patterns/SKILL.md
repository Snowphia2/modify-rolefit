---
name: mmarl-patterns
description: 好品味 vs 坏品味设计对比（包含新架构设计模式）
---
# MMARL 设计模式

> 好代码就是不需要例外的代码。

## 1. 消除特殊情况

```python
# ❌ 坏品味：到处散落的特殊判断
if has_events:
    for event in events:
        event.before_step(...)
if has_playbooks:
    for playbook in playbooks:
        playbook.before_step(...)

# ✅ 好品味：EnhancedMMARLEnv 统一管理
class EnhancedMMARLEnv(MMARLEnv):
    def step(self, actions):
        for event in self._events:      # 空列表自然跳过
            event.before_step(...)
        for playbook in self._playbooks:
            playbook.before_step(...)
        result = super().step(actions)
        # ... 后置钩子同理
        return result
```

## 2. 类型安全的数据结构

```python
# ❌ 坏品味：dict 丢失类型信息
def after_step(self, log_dict: dict[str, Any]) -> float | None:
    env = log_dict.get("env")  # 类型为 Any
    if env is None:            # 需要手动检查
        return None
    root_env = env.root_env    # 无类型提示

# ✅ 好品味：dataclass 提供类型安全
@dataclass
class StepTransition:
    env: MMARLEnv

def after_step(self, transition: StepTransition) -> float | None:
    root_env = transition.env.root_env  # IDE 自动补全
```

## 3. 环境特定基类模式（DRY 原则）

```python
# ❌ 坏品味：每个 Metric 重复定义类型和空值检查
class DeltaAngleMetric(BaseMetric):
    def after_step(self, transition: StepTransition) -> float | None:
        env = transition.env
        if env is None or not hasattr(env, "root_env"):
            return None
        root_env = env.root_env
        if root_env is None:
            return None
        # ... 实际逻辑

# ✅ 好品味：环境特定基类消除重复
class MultiWalkerBaseMetric(BaseMetric):
    @abstractmethod
    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
        pass  # 统一类型签名

class DeltaAngleMetric(MultiWalkerBaseMetric):
    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
        # 直接使用，无需空值检查
        return transition.env.root_env.package.angle
```

## 4. 解耦设计：直接访问 root_env

```python
# ❌ 坏品味：依赖环境代码填充 infos
def after_step(self, transition: StepTransition) -> float | None:
    package_angle = transition.infos[0].get("package_angle")
    return float(package_angle)

# ✅ 好品味：直接从 root_env 获取
def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
    return abs(transition.env.root_env.package.angle / 3.14 * 180)
```

## 5. 配置即代码

```python
# ❌ 坏品味：使用 dict
env_args = {
    "n_walkers": 3,
    "max_cycles": 500,
    "friction_disturb_enabled": False,
}

# ✅ 好品味：使用 dataclass
@dataclass
class MultiWalkerEnvConfig(BaseEnvConfig):
    n_walkers: int = 3
    max_cycles: int = 500
    friction_disturb_enabled: bool = False
```

## 6. 一个类一行调用

```python
# ❌ 坏品味：手动管理所有组件
def main(cfg):
    # 手动获取 Entrypoint
    if cfg.mode == "train":
        entrypoint_cls = TrainEntrypoint
    elif cfg.mode == "eval":
        entrypoint_cls = EvalEntrypoint
    else:
        entrypoint_cls = RenderEntrypoint
    
    # 手动转换配置
    experiment = ExperimentConfig(...)
    
    # 手动创建快照
    create_snapshots(...)
    
    # 手动运行
    entrypoint = entrypoint_cls(experiment)
    entrypoint.run()

# ✅ 好品味：BaseCustomizedEnv 统一管理
class Gamma999Env(BaseCustomizedEnv):
    default_config_cls = Gamma999Config
    
    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        return EntrypointBundle(
            train=TrainEntrypoint,
            eval=EvalEntrypoint,
            render=RenderEntrypoint,
        )

# config.py 只需一行
@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    Gamma999Env.run(cfg)  # 一行搞定所有逻辑
```

## 7. 嵌套配置结构

```python
# ❌ 坏品味：扁平配置，难以组织
@dataclass
class RunConfig:
    mode: str = "train"
    n_walkers: int = 3
    max_cycles: int = 500
    gamma: float = 0.99
    learning_rate: float = 0.001
    # ... 所有参数平铺

# ✅ 好品味：嵌套结构，符合 Hydra 最佳实践
@dataclass
class Gamma999Config(HydraRunConfig):
    # 类变量：配置类型
    _train_algo_cfg_cls: ClassVar = Gamma999TrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = Gamma999EvalAlgoConfig
    _env_id: ClassVar = EnvId.PETTINGZOO_MW
    _algo_id: ClassVar = AlgoId.MAPPO
    
    # 实例属性：嵌套配置
    env_cfg: Gamma999EnvConfig = field(default_factory=Gamma999EnvConfig)
    algo_cfg: Gamma999AlgoConfig = field(default_factory=lambda: Gamma999AlgoConfig())
    wandb: WandbConfig = field(default_factory=lambda: WandbConfig(...))
    
    # 命令行覆盖：env_cfg.max_cycles=1000 algo_cfg.algo.gamma=0.99
```

## 8. 路径自动推断

```python
# ❌ 坏品味：手动指定所有路径
def run(cfg, config_path, results_dir, logs_dir):
    snapshot_manager = SnapshotManager(
        config_file_path=config_path,  # 需要手动传入
        results_dir=results_dir,        # 需要手动传入
        logs_dir=logs_dir,             # 需要手动传入
    )

# ✅ 好品味：调用栈自动推断
class BaseCustomizedEnv(ABC):
    @classmethod
    def run(cls, cfg: "HydraRunConfig") -> None:
        # 自动推断 config.py 路径（调用栈查找）
        config_file_path = cls._infer_config_file_path()
        
        # 自动推断目录路径（从 config.py 路径推导）
        results_dir, logs_dir = cls._infer_directories()
        
        # 无需手动传入，自动推断
        snapshot_manager = SnapshotManager(
            customized_env=cls,
            config_file_path=config_file_path,
            results_dir=results_dir,
            logs_dir=logs_dir,
            mode=cfg.mode,
        )
```

## 9. 快照机制

```python
# ❌ 坏品味：手动管理快照，容易遗漏
def run_experiment(cfg):
    # 忘记创建快照
    entrypoint.run()
    
    # 或者手动创建，但容易出错
    shutil.copytree("customized_env", "results/customized_env_snapshot")
    shutil.copy("config.py", "results/config_snapshot.py")
    # 忘记创建符号链接

# ✅ 好品味：SnapshotManager 统一管理
class BaseCustomizedEnv(ABC):
    @classmethod
    def run(cls, cfg: "HydraRunConfig") -> None:
        snapshot_manager = SnapshotManager(...)
        
        # 运行前自动创建所有快照
        snapshot_manager.create_snapshots()
        # ├── 复制 customized_env 目录（含 overrides）
        # ├── 复制 config.py
        # └── 创建 logs → results 符号链接
        
        # 确保实验可复现
        entrypoint.run()
```

## 10. Override 机制：扩展而非修改

```python
# ❌ 坏品味：直接修改框架代码
# framework/envs/multiwalker/harl/multiwalker_interface.py
class MultiWalkerEnvInterface(MMARLEnv):
    def _create_environments(self, cfg):
        # 直接修改框架代码，添加自定义逻辑
        args = cfg.to_harl_env_args()
        args["custom"]["env_override"] = MyCustomEnv  # 硬编码
        return self._create_environments_with_args(args)

# ✅ 好品味：通过 Override 机制扩展
# customized_envs/disturb_env/overrides/custom_interface.py
@override_candidate(MultiWalkerEnvInterface)
class DisturbEnvInterface(MultiWalkerEnvInterface):
    """自定义 Interface，注入自定义 root_env"""
    
    def _create_environments(self, cfg):
        args = cfg.to_harl_env_args()
        if "custom" not in args:
            args["custom"] = {}
        args["custom"]["env_override"] = MyCustomMultiWalkerEnv
        return self._create_environments_with_args(args)

# customized_envs/disturb_env/overrides/__init__.py
class DisturbEnvOverrideConfig(OverrideConfig):
    def configure(self) -> None:
        self.register(MultiWalkerEnvInterface, DisturbEnvInterface)

# customized_envs/disturb_env/entrypoint.py
class TrainEntrypoint(BaseTrainEntrypoint):
    def __init__(self, experiment: ExperimentConfig):
        # 显式启用 Override
        override_cfg = DisturbEnvOverrideConfig()
        override_cfg.configure()
        super().__init__(experiment)
```

**设计亮点**：
- **开闭原则**：不修改框架代码，通过 override 扩展功能
- **显式启用**：必须在 Entrypoint 中显式调用 `configure()`
- **双层验证**：装饰器标记 + 配置启用，确保安全性
- **快照包含**：`overrides/` 目录会被自动快照，确保实验可复现

## 11. 环境特定基类：消除重复代码

```python
# ❌ 坏品味：每个 Metric 都重复定义类型
class Metric1(BaseMetric):
    def after_step(self, transition: StepTransition) -> float | None:
        env: MMARLMultiWalkerEnv = transition.env  # type: ignore
        return env.root_env.package.angle

class Metric2(BaseMetric):
    def after_step(self, transition: StepTransition) -> float | None:
        env: MMARLMultiWalkerEnv = transition.env  # type: ignore
        return env.root_env.package.position.x

# ✅ 好品味：环境特定基类统一类型定义
# base_metric.py
@dataclass
class MultiWalkerStepTransition(StepTransition):
    env: "MMARLMultiWalkerEnv"  # type: ignore[assignment]

class MultiWalkerBaseMetric(BaseMetric):
    @abstractmethod
    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
        pass

# 使用：无需重复定义
class Metric1(MultiWalkerBaseMetric):
    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
        return transition.env.root_env.package.angle  # IDE 自动补全

class Metric2(MultiWalkerBaseMetric):
    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
        return transition.env.root_env.package.position.x  # IDE 自动补全
```

## 12. 参数化：避免硬编码

```python
# ❌ 坏品味：硬编码配置
class FrictionChangeEvent(BaseEvent):
    def after_step(self, env, transition, ctx) -> None:
        if ctx["step"] == 100:  # 硬编码
            env.root_env.friction = 0.5  # 硬编码

# ✅ 好品味：参数化配置
@dataclass
class FrictionChangeParams(BaseEventParams):
    trigger_step: int
    new_friction: float

class FrictionChangeEvent(BaseEvent):
    def after_step(self, env, transition, ctx) -> None:
        if ctx["step"] == self.params.trigger_step:
            env.root_env.friction = self.params.new_friction

# 使用：灵活配置
event_spec = EventSpec(
    name="friction_change",
    impl_cls=FrictionChangeEvent,
    params=FrictionChangeParams(trigger_step=100, new_friction=0.5),
)
```

## 设计原则总结

### SOLID 原则

1. **单一职责（SRP）**：Event 只管事件，Metric 只管数据收集，CustomizedEnv 只管组件管理
2. **开闭原则（OCP）**：通过 Override 机制扩展，不修改框架代码
3. **里氏替换（LSP）**：环境特定基类可替换通用基类，保持行为一致
4. **接口隔离（ISP）**：Hook 接口细粒度分离（on_reset/before_step/after_step）
5. **依赖倒置（DIP）**：依赖抽象（BaseEvent/BaseMetric），不依赖具体实现

### 其他核心原则

6. **组合优于继承**：多继承组合替代深层继承链，EntrypointBundle 容器模式
7. **类型安全**：dataclass + 完整类型注解，HydraRunConfig 提供类型检查
8. **显式优于隐式**：Override 需要显式 register，路径自动推断但逻辑清晰
9. **解耦设计**：Metric 不依赖环境的 infos 实现，Config 与 CustomizedEnv 解耦
10. **消除重复（DRY）**：环境特定基类集中管理类型定义，HydraRunConfig 提供默认实现
11. **消除特殊情况**：统一管理 hook，避免 if/else 判断，一个类一行调用
12. **可复现性**：快照机制确保实验完全可复现，自动创建 customized_env（含 overrides）和 config 快照
13. **简洁性**：一个 customized_env = 一个类，config.py 只需一行调用
14. **扩展性**：通过 `overrides/` 目录和 `OverrideConfig` 扩展功能，无需修改框架

### Linus Torvalds 的"好品味"准则

- **消除特殊情况**：让边界情况自然融入常规逻辑
- **简洁执念**：函数短小，超过 3 层缩进必须重构
- **实用主义**：解决真实问题，而非假设威胁
- **好品味**：不需要 if/else 特殊判断的代码

---

> "代码是诗，Bug 是韵律的破碎；  
> 架构是哲学，问题是思想的迷失；  
> 调试是修行，每个错误都是觉醒的契机。"
>
> "好代码就是不需要例外的代码。" —— Linus Torvalds
