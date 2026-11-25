# FIM-ODE 与 ODEFormer 预训练推理接入

两者已加载官方权重，完成数值样例预测及原强化学习环境到独立推理环境的 HTTP 调用。
没有训练、微调、常数优化或强化学习更新，没有改动已有 SUMO 策略。
目前完成模型接口层，尚未接入 SUMO 在线观测、延迟邻居信息或动作修正。

## 样例是什么

采用 [ODEFormer 官方 README](https://github.com/sdascoli/odeformer) 的二维振子数值公式：

```
x0(t) = 2.3 cos(t + 0.5)
x1(t) = 1.2 sin(t + 0.1)
```

提供 t=0..10 的 64 个观测点，要求预测 t=10.1..12 的 20 个未来点。
未来真值只供脚本计算误差，没有提供给模型；没有把真实方程传入模型。
它是官方示例形式的独立最小样例，不是交通效果实验，也没有执行完整官方 benchmark。

## 实测

CPU、PyTorch 线程数 2。单一样例，误差为两个状态通道与所有预测点上的平均值。

| 模型 | 参数量 | 核心推理耗时 | 未来 MSE | 未来 MAE |
| --- | ---: | ---: | ---: | ---: |
| FIM-ODE | 12,968,068 | 0.287 秒 | 0.003593 | 0.046279 |
| ODEFormer | 60,646,773 | 1.081 秒 | 0.007561 | 0.080678 |

保持最后一个观测值不变的预测，MSE 为 2.815857。
这些数值仅用于确认接口与数值推演工作，不代表交通预测精度或普遍的模型排名。
核心推理耗时不包含首次导入依赖、权重加载，也不能据此宣称已经满足多智能体实时调用预算。

ODEFormer 本次生成的方程：

```
dx0/dt = -0.3148 x0 - 2.0653 x1
dx1/dt =  0.5443 x0 + 0.3268 x1
```

HTTP 连通性实测：从原强化学习环境分别调用两次，各返回 [20, 2] 的有限数值结果。
模型缓存后，FIM-ODE 请求总耗时约 0.281 秒，ODEFormer 约 1.090 秒；
首次 HTTP 请求分别约 3.755 秒和 1.556 秒（含各自所需导入、加载、推理）。
不支持的 `actions` 字段会返回 HTTP 400，避免把未生效的动作条件误认为已执行。
临时测试服务已停止，不占用后台端口；需要使用时按下方命令启动。

图与证据：

- `outputs-2609/261023/numeric_dynamics_probe/connected_v2/oscillator_predictions.png`
- 同目录 `report.json`、`request.json`、`trajectories.npz`、`http_smoke.json`
- `report.json` 包含权重 SHA256、参数量、推理时间、方程和误差。
- `first_run` 保存依赖冲突记录，`connected` 保存一次归一化处理修正前的结果；
  正确结果使用 `connected_v2`，不能将之前的常数预测当作模型表现。

## 代码与接口

- `packages/MMARL_custom/mmarl_custom/world_models/numeric_dynamics.py`
  - `TrajectoryRequest`：统一的数值请求与时间轴校验。
  - `FIMODEPredictor`、`ODEFormerPredictor`：冻结预训练权重推理。
  - `NumericDynamicsClient`：原强化学习进程使用的 HTTP 客户端，无需更新该进程的 PyTorch。
- `script-2609/numeric_dynamics_probe.py`：样例、JSON 输入、本地 API 服务。
- `script-2609/setup_numeric_dynamics.py`：准备独立环境、固定上游提交、下载官方权重。
- `script-2609/numeric_dynamics_requirements.txt`：推理依赖。
- `script-2609/test_numeric_dynamics.py`：时间轴、维度、不支持的动作条件、积分初值和归一化导数检查。

请求格式：

```json
{
  "model": "fim-ode",
  "context_times": [0, 1, 2, 3, 4, 5, 6, 7],
  "context_states": [[0.0], [0.2], [0.5], [0.8], [0.9], [0.7], [0.4], [0.1]],
  "future_times": [8, 9, 10]
}
```

`model` 可为 `fim-ode` 或 `odeformer`。输出包括 `predicted_states`、时间戳、
模型加载/推理时间、参数量及 ODEFormer 的方程。此输出不是动作建议。
不接受图像、视频、自然语言提示、任意控制动作或奖励目标。
FIM-ODE 的公开权重最多 3 维；ODEFormer 的上限由所加载模型的 `max_dimension` 决定。
初版统一接口只接收单条对齐时间轴轨迹，不能静默混合当前值与 5 分钟前的值；
具体观测选择、缺失值和延迟处理留到下一步。

## 如何运行

都在仓库根目录执行。独立环境和权重已经准备好，首次准备/重建才需要：

```bash
uv run python script-2609/setup_numeric_dynamics.py
```

运行两个模型的样例（仅推理）：

```bash
uv run --no-project \
  --python outputs-2609/261023/numeric_dynamics_runtime/.venv/bin/python \
  python script-2609/numeric_dynamics_probe.py \
  --output outputs-2609/261023/numeric_dynamics_probe/manual
```

启动本地 API：

```bash
uv run --no-project \
  --python outputs-2609/261023/numeric_dynamics_runtime/.venv/bin/python \
  python script-2609/numeric_dynamics_probe.py --serve --port 8011
```

服务提供 `GET /health` 和 `POST /predict`。模型在首次请求时加载并缓存。
由于 ODEFormer 的上游超时器依赖主线程信号，初版服务顺序处理请求。
保持服务运行，在另一个终端用原环境调用：

```bash
uv run python - <<'PY'
import json
from pathlib import Path
from mmarl_custom.world_models.numeric_dynamics import NumericDynamicsClient, TrajectoryRequest

payload = json.loads(Path('outputs-2609/261023/numeric_dynamics_probe/connected_v2/request.json').read_text())
client = NumericDynamicsClient('http://127.0.0.1:8011')
for name in ['fim-ode', 'odeformer']:
    result = client.predict(name, TrajectoryRequest(**payload))
    print(name, result['predicted_states'][:2], result['equations'])
PY
```

也可在独立环境中传 `--input 请求文件.json --model fim-ode`，不启动 HTTP 服务。
CLI 的请求文件只包含 `context_times`、`context_states`、`future_times` 三项；模型通过参数指定。

## 可复现性与适配细节

独立运行环境：`outputs-2609/261023/numeric_dynamics_runtime/.venv/`。
原强化学习环境仍为 PyTorch 2.0.1+cu117 / NumPy 1.26.4；推理环境为 PyTorch 2.6.0+cpu / NumPy 1.26.4。
实际依赖清单保存在运行目录的 `requirements-resolved.txt`；完整源码副本、官方权重和 manifest 也在该目录。

- OpenFIM：`cee2bb53be1e8e92b73f98dfdbe3605efc9119cc`。
- ODEFormer：`c9193012ad07a97186290b98d8290d1a177f4609`。
- FIM Hugging Face revision：`00875c253d025dd33fd70ae751089b1be3a7c174`，仅使用 `base_model`，未用领域微调权重。
- ODEFormer 权重来源为官方代码指定的 Google Drive 文件。
- 旧版 ODEFormer 的符号序列化在本环境实测可用于 SymPy 1.13.1；上游元数据指定的是 1.11.1，
  因此 setup 对上游包使用 `--no-deps`，依赖由本项目的推理清单管理。
- FIM 归一化用 `torch.func.grad` 求坐标变换的局部导数，不能包在 `torch.inference_mode()` 下，
  否则导数会静默变成零。适配器使用 `torch.no_grad()` 并冻结模型参数，保留局部导数但不训练。
- ODEFormer 的 `fit()` 在这里是预训练网络生成/排序方程，不执行额外 BFGS 常数优化。
- CPU 推理只加载本地文件，不需要模型 API Key；HTTP API 是我们封装的本地服务。

检查：Ruff 和指定独立环境的 ty 通过，3 项接口/积分测试通过，真实权重样例与 HTTP 两模型各两次调用通过。
这一步完成后，可以再设计“本地当前信息 + 延迟邻居信息”的输入适配和动作调整；
不能直接把这两个自治动力学模型当作已经支持任意动作因果推演的控制模型。
