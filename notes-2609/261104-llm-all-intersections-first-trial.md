# LLM直接决策：全21路口接口验证

日期：2026-11-04。

## 已完成的真实调用

模型：`nvidia/nemotron-3.5-bolt-e4b`，通过已配置的NVIDIA兼容接口调用。未微调，也未为某个路口写特定放行阈值。

同一套system提示用于全部21个路口；每个请求只包含该路口自己的输入。输入为自动解析的合法相位与服务车道/转向、当前本地信号状态、最近5个时刻的局部积压、已到时待入网需求、紧邻出口占用和IPPO建议动作。

测量范围统一限定为上游路径距离300米内，并在上一个受控信号处停止；真实车辆按其下一受控连接唯一归属，不把其他路口的动态状态拼进请求。输入使用仿真聚合传感器，因此比原68维IPPO新增了上游、pending和出口信息。该设置不能冒充与原IPPO完全相同的观测条件。

所有路口自动使用各自真实的2/3/4个绿灯相位，模型返回`phase_id`与简短理由。执行器只检查JSON、相位编号和动作mask，再交给原SUMO黄灯及绿灯约束执行；没有“积压8辆/未服务90秒”的动作规则。

本次使用seed9001，先执行原IPPO 180秒；在第180秒为21路口分别调用一次LLM，执行其动作请求并推进到190秒。

- 21次真实请求全部成功，21个相位编号均合法。
- 13个动作请求与原IPPO建议不同。
- 最终保存的实际请求动作数组与21个LLM输出逐项一致。
- IPPO权重保持冻结，检查点哈希未改变。
- 一次全网决策帧耗时约12.01秒（3个并发请求）；尚不能宣称满足10秒决策周期的实时预算。
- 成功回合的响应统计为95592输入token、1143输出token，共96735；不包含前期连通性和失败尝试。

这是全路口模型决策链路验证，不是正式抗扰动效果评价。一个全网决策帧不能支持LLM优于IPPO；部分语言理由仍需对照传感输入核验，合法相位不等于最优动作。本版`forecasts=None`，尚未把FIM/ODEFormer预测放入提示，因此不是“物理预测＋LLM”效果实验。

## 代码与接口

- `packages/MMARL_custom/mmarl_custom/decision/llm.py`：可替换ChatClient、统一提示、严格JSON与合法相位解析。
- `packages/MMARL_custom/mmarl_custom/envs/sumo/llm_observation.py`：SUMO信号结构与本地测量适配，不选择动作。
- `packages/MMARL_custom/mmarl_custom/envs/sumo/llm_decision.py`：逐路口独立请求、预算、日志、失败时仅回退该路口IPPO。
- `script-2609/run_ingolstadt21_llm_probe.py`：有界真实调用入口。

API密钥只从指定环境变量或工作区`.env`读取，日志和protocol仅保存变量名，不复制密钥。没有把服务端推理思维链写入记录，只保留最终JSON响应、短理由、模型标识及用量。

复现需更换输出目录：

```bash
uv run python script-2609/run_ingolstadt21_llm_probe.py \
  --model nvidia/nemotron-3.5-bolt-e4b \
  --seconds 190 --decision-start 180 --max-requests 21 --workers 3 \
  --output outputs-2609/261104/llm_all21_repeat
```

[真实汇总](../outputs-2609/261104/llm_all21_real_probe_v4_bolt/llm_summary.json) · [输入输出与动作](../outputs-2609/261104/llm_all21_real_probe_v4_bolt/llm_decisions.jsonl)

## 前期失败记录

- 旧Mistral Large 2目录虽可见，实际推理HTTP404；21个请求失败后中止，没有将IPPO回退算作成功LLM控制。
- Mistral Large 4已完成真实J16决策样例，返回相位2；但最初不设距离上限的逻辑进口道遍历，在有绕行环路的区域扩张过大，造成长提示和大量超时。该尝试中止、记录保留。
- 修正为统一300米边界后，大模型全网响应仍偏慢，终止其接口探针，再换已验证连通的小模型完成上面的21/21成功试验。旧目录中保留`aborted.json`，不作完成的评价回合。

## 后续比较

保持相同扩展本地信息和同一LLM决策器，比较不带预测、简单预测、FIM-ODE、ODEFormer提供的预测特征。原IPPO作为总效果参照，另需要相同观测范围的基线隔离额外传感收益。全21路口使用同一算法和提示，各自独立执行；不再为每个路口编写业务补偿规则。

6项新协议/真实环境测试与7项原补偿测试通过；修改Python文件Ruff自动修复检查、ty检查通过。TD-MPC2的连续电网试验另见`261104-tdmpc2-ieee118-first-trial.md`。

参考：
- LLMLight：https://github.com/usail-hkust/LLMTSCS
- LLM-Assisted Light：https://github.com/Traffic-Alpha/LLM-Assisted-Light
- 本次模型说明：https://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3_5-bolt-e4b

上述论文代码用于接口思路参考，本次适配器不是其官方完整复现。
