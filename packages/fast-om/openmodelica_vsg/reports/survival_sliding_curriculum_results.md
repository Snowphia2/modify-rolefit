# 滑动区间课程训练结果

　　起点为通过 0.79 秒的既有权重。目标每次增加 0.01 秒，在目标前后各 0.01 秒区间均匀采样。最终目标 0.97 秒连续三轮追加预算未通过，按规则结束。

　　本报告统一使用精细复核通过目标最高的阶段权重，目标为 0.96 秒。checkpoint 为 `/root/autodl-tmp/proj_elc/261008-100-vsg/openmodelica_vsg/results/marl_fault/survival_sliding_0p80_seed7/target_0.96_addition1/checkpoint.pt`，SHA256 为 `5ce93e02dfb2cf1aae4bf1ce78e38b50f848ed600fe0ea4c2f064ee5574ca58b`。表格与全部曲线均来自该权重的独立全过程 100 μs 复测，不混用逐点最佳权重。

　　后续 0.97 秒阶段出现已学能力退化，最后一轮权重通过上限下降至 0.81 秒。逐轮未通过点仍列于下表；原最后一轮报告与曲线保存在 `survival_sliding_last_round_archive`，用于记录退化过程。

| 目标 | 采样区间 | 追加轮次 | 实际步数 | 精细复核未通过点 |
|---|---|---|---|---|
| 0.80 | [0.79, 0.81] | 1 | 600000 | [] |
| 0.81 | [0.8, 0.82] | 1 | 600000 | [] |
| 0.82 | [0.81, 0.83] | 1 | 600000 | [] |
| 0.83 | [0.82, 0.84] | 1 | 600000 | [] |
| 0.84 | [0.83, 0.85] | 1 | 600000 | [0.85] |
| 0.85 | [0.84, 0.86] | 1 | 600000 | [] |
| 0.86 | [0.85, 0.87] | 1 | 600000 | [] |
| 0.87 | [0.86, 0.88] | 1 | 600000 | [] |
| 0.88 | [0.87, 0.89] | 1 | 600000 | [] |
| 0.89 | [0.88, 0.9] | 1 | 600000 | [] |
| 0.90 | [0.89, 0.91] | 1 | 600000 | [] |
| 0.91 | [0.9, 0.92] | 1 | 600000 | [] |
| 0.92 | [0.91, 0.93] | 1 | 600000 | [] |
| 0.93 | [0.92, 0.94] | 1 | 600000 | [] |
| 0.94 | [0.93, 0.95] | 1 | 600000 | [0.95] |
| 0.95 | [0.94, 0.96] | 1 | 600000 | [] |
| 0.96 | [0.95, 0.97] | 1 | 600000 | [0.97] |
| 0.97 | [0.96, 0.98] | 1 | 600000 | [0.95, 0.96, 0.97, 0.98] |
| 0.97 | [0.96, 0.98] | 2 | 1200000 | [0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98] |
| 0.97 | [0.96, 0.98] | 3 | 2400000 | [0.82, 0.83, 0.84, 0.85, 0.86, 0.87, 0.88, 0.89, 0.9, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98] |

　　目标点及此前 0.01 秒网格全过程 100 μs 复核通过后推进；区间上端只作诊断。完整 rollout 为 12288 联合转移，n_minibatch=1，继承权重及 Adam 状态。追加预算依次为 60 万、120 万、240 万步，各轮重新初始化回合和随机采样。

| 故障时长 | 默认参数 | 最佳阶段策略 | 策略失步时刻 |
|---|---|---|---|
| 0.60 秒 | 失步 | 存活 | None |
| 0.61 秒 | 失步 | 存活 | None |
| 0.62 秒 | 失步 | 存活 | None |
| 0.63 秒 | 失步 | 存活 | None |
| 0.64 秒 | 失步 | 存活 | None |
| 0.65 秒 | 失步 | 存活 | None |
| 0.66 秒 | 失步 | 存活 | None |
| 0.67 秒 | 失步 | 存活 | None |
| 0.68 秒 | 失步 | 存活 | None |
| 0.69 秒 | 失步 | 存活 | None |
| 0.70 秒 | 失步 | 存活 | None |
| 0.71 秒 | 失步 | 存活 | None |
| 0.72 秒 | 失步 | 存活 | None |
| 0.73 秒 | 失步 | 存活 | None |
| 0.74 秒 | 失步 | 存活 | None |
| 0.75 秒 | 失步 | 存活 | None |
| 0.76 秒 | 失步 | 存活 | None |
| 0.77 秒 | 失步 | 存活 | None |
| 0.78 秒 | 失步 | 存活 | None |
| 0.79 秒 | 失步 | 存活 | None |
| 0.80 秒 | 失步 | 存活 | None |
| 0.81 秒 | 失步 | 存活 | None |
| 0.82 秒 | 失步 | 存活 | None |
| 0.83 秒 | 失步 | 存活 | None |
| 0.84 秒 | 失步 | 存活 | None |
| 0.85 秒 | 失步 | 存活 | None |
| 0.86 秒 | 失步 | 存活 | None |
| 0.87 秒 | 失步 | 存活 | None |
| 0.88 秒 | 失步 | 存活 | None |
| 0.89 秒 | 失步 | 存活 | None |
| 0.90 秒 | 失步 | 存活 | None |
| 0.91 秒 | 失步 | 存活 | None |
| 0.92 秒 | 失步 | 存活 | None |
| 0.93 秒 | 失步 | 存活 | None |
| 0.94 秒 | 失步 | 存活 | None |
| 0.95 秒 | 失步 | 存活 | None |
| 0.96 秒 | 失步 | 存活 | None |
| 0.97 秒 | 失步 | 失步 | 11.91949999998556 |
| 0.98 秒 | 失步 | 失步 | 11.731699999985997 |

　　双方采用同一初态和 30 秒期限。有限时域单种子存活不能证明永久稳定；三轮未通过不能证明不存在可行策略。

### 0.60 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.60s.png)

### 0.61 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.61s.png)

### 0.62 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.62s.png)

### 0.63 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.63s.png)

### 0.64 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.64s.png)

### 0.65 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.65s.png)

### 0.66 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.66s.png)

### 0.67 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.67s.png)

### 0.68 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.68s.png)

### 0.69 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.69s.png)

### 0.70 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.70s.png)

### 0.71 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.71s.png)

### 0.72 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.72s.png)

### 0.73 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.73s.png)

### 0.74 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.74s.png)

### 0.75 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.75s.png)

### 0.76 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.76s.png)

### 0.77 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.77s.png)

### 0.78 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.78s.png)

### 0.79 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.79s.png)

### 0.80 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.80s.png)

### 0.81 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.81s.png)

### 0.82 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.82s.png)

### 0.83 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.83s.png)

### 0.84 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.84s.png)

### 0.85 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.85s.png)

### 0.86 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.86s.png)

### 0.87 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.87s.png)

### 0.88 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.88s.png)

### 0.89 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.89s.png)

### 0.90 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.90s.png)

### 0.91 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.91s.png)

### 0.92 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.92s.png)

### 0.93 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.93s.png)

### 0.94 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.94s.png)

### 0.95 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.95s.png)

### 0.96 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.96s.png)

### 0.97 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.97s.png)

### 0.98 秒

![默认参数对照](survival_sliding_curriculum_curves/fault_0.98s.png)
