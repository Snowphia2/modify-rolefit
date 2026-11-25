# runs 与 results

`runs/` 负责运行入口，`results/` 保存快照与输出。两者路径由 `BaseCustomizedEnv.run()` 自动推断。

## runs 入口结构

```text
sources/new_arch/runs/
  251225/
    baseline_gamma999/
      config.py
      logs/
```

示例入口（节选）：

```python
@dataclass
class RunConfig(Gamma999Config):
    mode = RunMode.TRAIN

@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    Gamma999Env.run(cfg)
```

> 运行命令统一使用 `uv run`：
> `uv run -m sources.new_arch.runs.251225.baseline_gamma999.config`

## results 输出结构

```text
sources/new_arch/results/
  251225/
    1530_42158/
      train/
        customized_env_snapshot/
        config_snapshot.py
        result/
```

## logs 软链接

`runs/.../logs/<timestamp>/<mode>/results` 指向 `results/.../<mode>/result`。

## 设计原则

- **一行调用**：config.py 不承载业务逻辑。
- **可复现**：每次运行自动生成快照。
- **可审计**：results 与 logs 结构一致。
