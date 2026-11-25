# 冻结FIM-ODE / ODEFormer在线API与IPPO动作补偿

日期：2026-10-29。已完成实际HTTP推理和SUMO闭环试跑。
不训练/微调两个物理模型，不更新IPPO actor/critic，不改变当前奖励。

2026-10-30更新：用户将新实验遥测延迟定为60秒，代码默认值已统一更新。
下文30秒的协议、时延和结果保留为此前真实试跑记录，不代表60秒结果。
60秒指每条消息到达时至少陈旧一分钟；传感器仍每10秒采样，不是每分钟才发送一条。

## 实现路径

```text
独立Python环境加载官方冻结模型 -> 本地HTTP /predict
                                     ↑ 仅传已到达的历史遥测
J16上游虚拟聚合传感器 -> 延迟30秒 -> 当前/未来积压估计
冻结IPPO提出动作 -----------------> 同一补偿规则 -> 合法相位 -> SUMO
```

这是状态预测辅助的外部动作包装，不是候选动作MPC。
API不支持actions，不能把输出解释为不同相位的反事实后果。
ODEFormer代码中的fit是冻结模型生成/排序符号方程的接口，不是在此训练网络或执行参数微调。

## 第一版信息边界

第一版采用新增的、带30秒延迟的J16上游聚合遥测；不是仅靠原68维观测推断盲区。
用户偏好问题未收到回复时按这一已说明的默认条件实现，其他信息条件需单独比较。

- 虚拟传感器测量`10425609#0`、`10425609#1`及中间无信号连接内的停车车辆，按ID去重。
- 加上实际已到时但未入网、来源为`10425609#0`的车辆，得到一维backlog。
- 当前测量进入延迟队列，至少30秒后才交给补偿器。补偿器只接收已释放历史和当前本地信号状态。
- 当前真值在独立CSV中用于评估，不传入模型或动作选择函数。
- 路线文件只用于pending车辆ID的来源归属，没有传入未来出发计划或未来真值。
- IPPO actor仍使用原68维输入，不拼接新维度，不更新参数。新信息由外部补偿器使用。
- 这是模拟器构造的延迟传感器条件，真实部署中pending与来源积压是否可测必须另行确定。
  不能将该设置与原先完全没有这条遥测的IPPO视为相同信息条件。

## 默认补偿规则

仅修改J16/gneJ143/agent15，其余20路口原样执行。

1. 保存最近最多32个已到达的10秒采样，至少8个且有变化才调用模型。
2. API每60仿真秒最多调用一次；上下文时间转换成分钟，预测当前、30秒后、60秒后的积压。
3. 预测最大积压不低于8辆，且本地观测到该方向至少90秒未得到绿灯服务时，
   将IPPO请求改为合法相位2一次。其余时刻使用IPPO动作。
4. 保留SUMO-RL黄灯、最小/最大绿灯和合法相位约束。不会训练或替换原actor。
5. 阈值8、90秒、延迟30秒、刷新60秒在试跑前固定，本次没有根据结果调到“模型获胜”。

三种补偿使用同一规则，只替换估计来源：保持最新旧值、FIM-ODE、ODEFormer。
模型缓存预测覆盖区间内使用插值；过期、恒定序列、历史不足时回退到最新已到达旧值。
API超时、异常、错误模型标识、非有限值、时间轴/维度不符、负积压或超过2000上限时，
记录原因并回退旧值规则。模型响应必须声明未训练且不支持动作干预。
不会把失败/跳过请求计作模型成功，也不会在失败时伪造预测。

这条规则旨在打通接口和处理已知方向饥饿，仍可能受放行时长不足、其他方向等待、
预测误差和动作后状态分布变化影响，不是已经验证最优的交通控制器。

## 真实开发性试跑

seed9001，各组900仿真秒，16:00–16:15，同一IPPO checkpoint。
模型与同规则旧值组使用相同信息范围和时间延迟；原IPPO保留作基线。

| 模式 | 受控入口平均队列 | 全网平均停车 | 完成车辆 | 终点pending | 动作覆盖 | 有效API / 失败 |
|---|---:|---:|---:|---:|---:|---:|
| 原IPPO | 21.34 | 87.69 | 654 | 71 | 0 | 0 / 0 |
| 旧值＋同规则 | 22.09 | 86.94 | 675 | 44 | 8 | 0 / 0 |
| FIM-ODE＋同规则 | 20.93 | 87.04 | 674 | 47 | 7 | 14 / 0 |
| ODEFormer＋同规则 | 22.44 | 86.59 | 668 | 47 | 7 | 14 / 0 |

![开发性试跑曲线](../outputs-2609/261029/ingolstadt21_api_compensation_pilot/comparison.png)

两个模型各有7次覆盖明确使用有效API/缓存预测，链路不是“只调用但没参与决策”。
原IPPO动作、队列和时间轴与此前完整评估的前900秒逐项一致。
实际控制输入的最短遥测年龄均为30秒，API请求上下文严格早于预测时点。

缓存加载后的HTTP耗时：FIM-ODE均值0.156秒、最大0.190秒；
ODEFormer均值1.518秒、最大2.256秒。只是本机14次开发样本，不是吞吐或实时性保证。
冷启动会更慢，超时会触发回退。

**结论：接入路径已打通；尚未证明物理模型的独立收益。**
旧值补偿的完成量略高、pending略低。单seed、15分钟、只覆盖一个已知位置，
不能归纳为模型优于简单规则或已解决整小时拥堵，也未排除原策略训练不足的影响。
后续需要完整时窗、多个开发seed和更充分训练的策略，再保留独立最终测试集。

## 权重与验证

- 物理模型权重SHA256与10月23日预训练接入记录一致，试跑后再次检查未改变。
- 各组加载的21份IPPO actor文件前后哈希不变，actor requires_grad关闭，评估不构造优化器。
- 6项测试通过：消息延迟、请求历史边界、真实API合同、缓存、负预测/超时回退、合法动作与服务间隔。
  单元测试用替身隔离失败路径，实际模型参与由真实HTTP闭环记录另行确认。
- 修改文件Ruff与ty检查通过。
- 原网络相位安全警告保留，不将一次试跑视为完整安全验收。

产物：`outputs-2609/261029/ingolstadt21_api_compensation_pilot/`。

- `comparison.csv/png`、`results.json`：四组指标。
- `physical_model_identity.json`：官方权重、上游提交、前后哈希验证。
- 各模式目录`information_contract.json`、`compensation_decisions.jsonl`：信息边界、模型请求/返回、时延、缓存/回退、修正动作。
- `compensation_truth.csv`：只供评估的当前真值，与控制器输入分离。
- `compensation_summary.json`、`trajectory.npz`、SUMO的tripinfo/summary和日志。

## 启动API

本次服务已在本机`http://127.0.0.1:8012`运行，两模型已加载。
重启机器或服务停止后，从仓库根目录在一个终端运行：

```bash
uv run --no-project \
  --python outputs-2609/261023/numeric_dynamics_runtime/.venv/bin/python \
  python script-2609/numeric_dynamics_probe.py --serve --port 8012
```

这是独立环境中的本地模型服务，不是外部付费托管API。端口已被同一服务占用时无需重复启动。

## 运行完整一小时

在另一个终端，从仓库根目录执行：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python script-2609/run_ingolstadt21_compensation.py \
  --seconds 3600 --seed 9001 --delay 60 --refresh 60 \
  --api-url http://127.0.0.1:8012 \
  --output outputs-2609/261030/ingolstadt21_api_compensation_delay60_seed9001
```

默认顺序执行ippo、persistence、fim-ode、odeformer，避免顺序API服务的排队影响时延。
只运行两个物理模型可加`--modes fim-ode odeformer`，正式比较仍应保留旧值组。
输出目录存在时拒绝覆盖，重复实验须换目录。
更换seed时同时改输出名，不能把本次开发seed反复调参后当作未使用测试集。

更换更强IPPO权重：加`--checkpoint /绝对路径/train/result/models/latest`，
需要对应训练config.json及21份actor权重；该入口拒绝共享参数的MAPPO权重。

汇总任意一次同seed多模式运行：

```bash
uv run python script-2609/summarize_ingolstadt21_compensation.py \
  outputs-2609/261030/ingolstadt21_api_compensation_delay60_seed9001
```

代码：
- `packages/MMARL_custom/mmarl_custom/world_models/traffic_compensation.py`：纯延迟历史控制器。
- `script-2609/ingolstadt21_compensation_runtime.py`：遥测延迟、局部信号服务和SUMO动作包装。
- `script-2609/run_ingolstadt21_compensation.py`：冻结执行入口。
- `script-2609/test_traffic_compensation.py`：边界与回退测试。
