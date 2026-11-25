# 运行入口审阅

　　审阅对象为 `scripts/run_case.py`。本次核查超时清理、同名产物、源文件哈希与初始化元数据，没有中断正在执行的整网任务。网络实现负责人已根据首轮审阅修订运行入口，以下按修订后的源码记录。

## 已落实的保护

| 项目 | 当前实现 | 证据边界 |
|---|---|---|
| 超时清理 | `omc` 通过 `start_new_session=True` 进入独立进程组，超时后向该组发出 `SIGKILL`，调用 `communicate()` 等待，并写入 `status=timeout`。 | 能覆盖仍留在该进程组内的子进程；审阅时并未将其他任务的在运行 `omc` 判为残留。 |
| 构建隔离 | `--tag` 同时进入 build 和 results 目录名；`--check-only` 使用独立 `_check` 目录。 | 同一 tag 重复运行仍会复用路径，调用方需赋予唯一 tag。 |
| 源文件快照 | 启动前核对原始 SLX 与 `.m` 的真实 SHA-256；复制三份 Modelica 文件、提取 JSON、算例 JSON 和两个原始文件到 `build/.../source_snapshot`，`omc` 从快照载入模型。 | 当前磁盘原始文件哈希与 `cases.json` 一致。快照内部文件哈希写入 `run.json`。 |
| 结果验证 | 原始 CSV 检查修改时间、时间终点、列数和有限数值；原始与 canonical CSV 均记录 SHA-256。 | 结果验证说明本次文件完整，不能替代 MATLAB 参考一致性。 |
| 失败状态 | 启动标为 `running`；超时、OpenModelica 错误、原始 CSV 校验和 canonical 导出异常写入 `timeout` 或 `failed`。完整导出后才将构建状态写为 `completed`。 | 读取结果时仍需核对两个元数据状态与 CSV 哈希。 |
| canonical 导出 | 先写 `signals.csv.pending`，然后原子替换目标 CSV；元数据同样先写 `.pending` 再替换。 | 同 tag 并发执行没有文件锁，调用方应避免并发复用 tag。 |

　　首轮审阅指出的超时保留旧完成元数据、canonical 导出前标记完成、只复制配置中的源文件哈希等问题，已在当前实现中处理。`run_case.py` 的原始文件路径采用当前项目中的 `IEEEcase39_全VSG/NE39bus.slx` 与 `NE39bus_data.m`；本次实测 SHA-256 与 `cases.json` 声明一致。

## 仍需保留的范围限制

　　`source_startup_candidate` 明确表示 OpenModelica 启动候选。`initialization_note` 现在依据本次日志是否包含“初始条件未完全指定”警告填写，但 SPS 隐藏状态、受控电压源初始化及未连接 Sum 输入的数值行为仍缺 MATLAB 有效参数与轨迹证据。现有 `results/B0_2s/metadata.json` 是早期版本产物，不能因运行入口修订自动获得新验证状态；新结果应通过独立 tag 与源码快照哈希识别。

　　同一 tag 并发复用仍可能交叉写入 `run.mos`、`run.json` 或 canonical 目录；`--timeout` 当前允许零与负值，参数校验尚未覆盖该输入。此两项未在本次审阅中复现为错误。运行状态、源码快照和数值结果已经形成可追溯链；完整 20 秒数值可信度与跨工具对照需后续验证。
