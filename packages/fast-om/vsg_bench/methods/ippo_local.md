# 本地IPPO：训练、续训与冻结评价

2026-11-01。方法名为`ippo_local`，沿用Fast-OM自带训练接口，尚未接入MMARL/HARL。

## 方法定义

每台可控VSG拥有独立actor、本地value网络和一个仅优化本机网络的Adam优化器。54台VSG对应54套学习器，不共享参数、回报或优势归一化统计。

每台输入8维：频率偏差、RoCoF、有功功率、母线电压、前一轮平滑M/D命令、已用时间比例、剩余时间比例。没有全网均值、其他设备状态、邻居消息或未来事件时间表。

每台奖励独立计算：

```text
e_i = f_i - reference_hz
r_i = -alpha(abs(e_i)) * e_i^2 - 5 * RoCoF_i^2
alpha = 100 / 1000 / 1500 / 2000
对应 abs(e_i) < 0.1 / < 0.2 / < 0.3 / 其他，单位Hz
```

停运设备不参与后续策略更新。物理电网的失步、安全终止和时间终点仍是全环境结束条件，设备退出还会切断本机价值bootstrap；没有把全网失败惩罚广播成本地奖励。

动作是每台2维连续量，通过已有RelativeActionAdapter变成M、D：基准0.25–4倍、平滑系数0.2。IEEE118默认基准M=0.02、D=0.2。动作变换与已有MAPPO保持一致。

复用关系：

```text
train_ippo.py：CLI参数
  → train.py：共同采样、回合管理、更新调度和检查点流程
    → ippo.py：本地观测、奖励契约
    → algorithms/ppo.py：独立PPO，支持团队或逐agent奖励
    → backends.py / controllers.py：原电气求解与动作转换
policy.py：识别ippo_local检查点并执行冻结推理
```

没有复制一套新的PPO算法或仿真循环。原kang_ppo_adapted继续使用原团队奖励；新方法明确使用逐agent奖励。

## 正式训练

从Fast-OM目录运行，输出目录必须不存在：

```bash
cd /root/2609-mmarl/packages/fast-om
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python -m vsg_bench.train_ippo \
  vsg_bench/configs/ieee118_load_pulse_interface_probe_v1.json \
  --steps 100800 --rollout 128 --batch 128 --hidden 64 64 --seed 7 \
  --electrical-backend python --log-interval 1000 \
  --output /root/2609-mmarl/outputs-2609/261101/fast_om_ippo_train100800
```

`steps`按联合环境步计数，不乘54；该场景每步0.01秒、每回合1秒。100800步约为1008个完整回合的预算，实际早停可能使回合数不同。进度每1000步打印；检查点和完整训练报告在本次预算结束后写出。

这是已跑通的轻扰动场景，先用于训练流程与基线建立，不意味着100800步足够学好，也不预设能超过固定参数或MAPPO。

输出包括checkpoint.pt、resolved_config.json、training_report.json、provenance.json和源码快照。resolved_config明确记录本地观测与奖励契约。

## 继续训练

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python -m vsg_bench.train_ippo \
  vsg_bench/configs/ieee118_load_pulse_interface_probe_v1.json \
  --steps 100800 \
  --resume /root/2609-mmarl/outputs-2609/261101/fast_om_ippo_train100800/checkpoint.pt \
  --output /root/2609-mmarl/outputs-2609/261101/fast_om_ippo_continue100800
```

这里的steps为追加步数。恢复学习器、优化器、电气状态、动作平滑状态、随机数和待更新轨迹；不在续训时改变网络、采样配置或物理场景。需要保留未满rollout的采样时，可在前一段使用`--preserve-rollout`。

已有MAPPO检查点与本地IPPO的网络、信息范围不同，不能作为本方法的resume输入。公共训练器实现变更也会触发原有源码版本检查；不绕过此检查将历史运行冒充精确续训，需保留对应源码快照。

## 冻结评价

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python -m vsg_bench.evaluate \
  vsg_bench/configs/ieee118_load_pulse_interface_probe_v1.json \
  --checkpoint /root/2609-mmarl/outputs-2609/261101/fast_om_ippo_train100800/checkpoint.pt \
  --electrical-backend python \
  --output /root/2609-mmarl/outputs-2609/261101/fast_om_ippo_train100800_eval
```

输出signals.npz与result.json等原有评估产物，使用确定性动作、不执行优化更新。加载时检查本地观测版本、特征顺序、地图、决策间隔和设备映射。

本机验证使用Python电气后端。EnvPool入口沿用原支持，但本机C++依赖未完成，不能把这次Python验证当成EnvPool验证。

## 验证

新增测试覆盖：其他设备数据不改变本机观测/奖励、其他设备奖励不改变本机更新、真实电气环境训练、保留部分rollout的精确续训、冻结评价。另运行原PPO、续训、MAPPO与观测/奖励回归测试。

在IEEE118上执行128联合步短训练，检查54套actor/value参数均发生更新且有限，再执行32步续训和完整1秒冻结评价。此次只验证训练链路，不报告控制效果提升。
