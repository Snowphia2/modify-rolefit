# 快照与路径推断

实验的可复现性依赖快照机制。`BaseCustomizedEnv.run()` 会自动完成快照与路径推断。

## 快照内容

- `customized_env_snapshot/`：完整复制 customized_env（含 overrides）
- `config_snapshot.py`：运行时配置
- `logs` → `results`：符号链接

## 路径推断

- `config.py` 通过调用栈推断。
- `results`：推断到 `sources/new_arch/results/`。
- `logs`：与 config.py 同目录下的 `logs/`。

## run_group

- 优先使用 `run_group.manual_path`（若配置）。
- 否则通过 `PathManager.generate_run_group(env_name)` 生成。

## 设计收益

- 运行入口无额外参数传递，减少人为错误。
- 快照结构稳定，便于实验审计。
