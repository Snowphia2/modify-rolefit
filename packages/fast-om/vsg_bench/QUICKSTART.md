# 推荐使用入口

　　当前交付范围见[精简范围](/root/autodl-tmp/proj_elc/261008-100-vsg/vsg_bench/RELEASE_SCOPE.md)。日常训练与评价使用EnvPool；独立OpenModelica用于数值核验。以下命令在仓库根目录运行，输出目录已存在时会拒绝覆盖。

## 环境与固定控制评价

```bash
.venv-marl/bin/python -m vsg_bench.envpool_build
.venv-marl/bin/python -m vsg_bench.evaluate vsg_bench/configs/ieee118_load_pulse_interface_probe_v1.json --electrical-backend envpool --output outputs/vsg_bench/quickstart_fixed
```

　　示例网络有118母线、54台可控VSG。母线59在0.2秒增加10MW恒阻抗名义负荷，0.4秒撤回；观察1秒，确认窗0.2秒。该配置用于执行预检，不能作为正式方法排名。恒阻抗名义MW对应初始电压，实际消耗随电压变化。

## 三种多智能体基线

```bash
.venv-marl/bin/python -m vsg_bench.train_independent_batch vsg_bench/configs/ieee118_load_pulse_interface_probe_v1.json --method kang_ppo_adapted --steps 64 --num-envs 2 --num-threads 2 --rollout-steps 8 --batch 8 --hidden 16 16 --seed 7 --output outputs/vsg_bench/quickstart_kang
.venv-marl/bin/python -m vsg_bench.train_independent_batch vsg_bench/configs/ieee118_load_pulse_interface_probe_v1.json --method yang_sac_adapted --steps 64 --num-envs 2 --num-threads 2 --batch 8 --hidden 16 16 --replay-capacity 128 --seed 7 --output outputs/vsg_bench/quickstart_yang
.venv-marl/bin/python -m vsg_bench.train_mappo_batch vsg_bench/configs/ieee118_load_pulse_interface_probe_v1.json --method mappo_stab --steps 64 --num-envs 2 --num-threads 2 --rollout-steps 8 --batch 8 --hidden-dim 16 --deviation-window-s .02 --information-mode common_causal --seed 7 --output outputs/vsg_bench/quickstart_mappo
```

　　预算64表示两个电网累计64次联合决策，即32次批量调用。每个电网有54名agent，预算没有乘以agent数。这些命令验证采样、参数更新和检查点保存，预算不足以支持学习收益结论。论文适配采用绝对M/D与统一倍率边界，方法名保留adapted；论文原始H/下垂与补充假设见方法说明。

## 冻结策略评价

```bash
.venv-marl/bin/python -m vsg_bench.evaluate vsg_bench/configs/ieee118_load_pulse_interface_probe_v1.json --electrical-backend envpool --checkpoint outputs/vsg_bench/quickstart_mappo/checkpoint.pt --output outputs/vsg_bench/quickstart_mappo_frozen
```

　　Kang和Yang使用各自目录中的checkpoint.pt，以相同场景冻结评价。正式训练使用train套件，固定参数或模型选择使用validation，最终比较使用test；测试清单不能用于调参。

## 产物与证据

| 文件 | 用途 |
|---|---|
| scenario.json | 网络、事件、任务阈值与时域 |
| runtime_manifest.json | EnvPool模型和二进制身份 |
| signals.npz | 原始电气轨迹、运行掩码和施加参数 |
| result.json | 指标、失败与事件时间 |
| checkpoint.pt | 策略及可恢复训练状态 |
| provenance.json、source_snapshot | 软件版本、源码和文件哈希 |

　　恢复训练使用各训练器的--resume，--steps表示新增联合步。PPO/MAPPO分段执行需要--preserve-rollout保留未满rollout；恢复时软件、场景、物理模型与配置合同应一致。历史冻结实验保留原运行时，当前工作区改动不会被静默加入旧检查点。

　　已执行结果见[结果索引](/root/autodl-tmp/proj_elc/261008-100-vsg/vsg_bench/RESULTS_INDEX.md)。数值资格只覆盖登记源码、场景、控制器和采样信号；固定控制通过不能替代任意学习动作的独立原生验证。时长扫描报告网格上的通过区间和非单调结果，不能把网格最大通过点称为精确CCT。

## 调优固定控制

```bash
.venv-marl/bin/python -m vsg_bench.suite vsg_bench/configs/quickstart/validation.json --electrical-backend envpool --tune-factors .5 1 --output outputs/vsg_bench/quickstart_tuned
.venv-marl/bin/python -m vsg_bench.evaluate vsg_bench/configs/ieee118_load_pulse_interface_probe_v1.json --electrical-backend envpool --selected-control outputs/vsg_bench/quickstart_tuned/selected_fixed.json --output outputs/vsg_bench/quickstart_tuned_frozen
```

　　接口示例验证集采用12MW脉冲、0.25秒投入和0.45秒撤回，与训练预检的10MW脉冲参数不同。两个倍率形成四组M/D组合，仅用于检查验证选择和冻结载入。正式比较仍应采用完整、互斥的train/validation/test清单。
