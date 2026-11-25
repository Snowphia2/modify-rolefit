# 0.77–0.80 秒单轮课程 reset

　　继承既有最终权重和 Adam 状态，重新初始化回合与随机采样。区间均匀采样 0.77–0.80 秒，预算 600000 联合步，实际训练 600000 步。完整 rollout 为 12288 条联合转移，n_minibatch=1。

| 故障时长 | 默认参数 | reset 前 | reset 后 | reset 后失步时刻 |
|---|---|---|---|---|
| 0.60 秒 | 失步 | 存活 | 存活 | None |
| 0.61 秒 | 失步 | 存活 | 存活 | None |
| 0.62 秒 | 失步 | 存活 | 存活 | None |
| 0.63 秒 | 失步 | 存活 | 存活 | None |
| 0.64 秒 | 失步 | 存活 | 存活 | None |
| 0.65 秒 | 失步 | 存活 | 存活 | None |
| 0.66 秒 | 失步 | 存活 | 存活 | None |
| 0.67 秒 | 失步 | 存活 | 存活 | None |
| 0.68 秒 | 失步 | 存活 | 存活 | None |
| 0.69 秒 | 失步 | 存活 | 存活 | None |
| 0.70 秒 | 失步 | 存活 | 存活 | None |
| 0.71 秒 | 失步 | 存活 | 存活 | None |
| 0.72 秒 | 失步 | 存活 | 存活 | None |
| 0.73 秒 | 失步 | 存活 | 存活 | None |
| 0.74 秒 | 失步 | 存活 | 存活 | None |
| 0.75 秒 | 失步 | 存活 | 存活 | None |
| 0.76 秒 | 失步 | 存活 | 存活 | None |
| 0.77 秒 | 失步 | 失步 | 存活 | None |
| 0.78 秒 | 失步 | 失步 | 存活 | None |
| 0.79 秒 | 失步 | 失步 | 存活 | None |
| 0.80 秒 | 失步 | 失步 | 失步 | 12.23649999998482 |

　　双方为同一初态、故障位置和 30 秒期限，最终评估采用全过程 100 μs 积分。此为单种子续训结果，存活不等同于永久稳定。

### 0.60 秒

![对照曲线](survival_narrow_reset_curves/fault_0.60s.png)

### 0.61 秒

![对照曲线](survival_narrow_reset_curves/fault_0.61s.png)

### 0.62 秒

![对照曲线](survival_narrow_reset_curves/fault_0.62s.png)

### 0.63 秒

![对照曲线](survival_narrow_reset_curves/fault_0.63s.png)

### 0.64 秒

![对照曲线](survival_narrow_reset_curves/fault_0.64s.png)

### 0.65 秒

![对照曲线](survival_narrow_reset_curves/fault_0.65s.png)

### 0.66 秒

![对照曲线](survival_narrow_reset_curves/fault_0.66s.png)

### 0.67 秒

![对照曲线](survival_narrow_reset_curves/fault_0.67s.png)

### 0.68 秒

![对照曲线](survival_narrow_reset_curves/fault_0.68s.png)

### 0.69 秒

![对照曲线](survival_narrow_reset_curves/fault_0.69s.png)

### 0.70 秒

![对照曲线](survival_narrow_reset_curves/fault_0.70s.png)

### 0.71 秒

![对照曲线](survival_narrow_reset_curves/fault_0.71s.png)

### 0.72 秒

![对照曲线](survival_narrow_reset_curves/fault_0.72s.png)

### 0.73 秒

![对照曲线](survival_narrow_reset_curves/fault_0.73s.png)

### 0.74 秒

![对照曲线](survival_narrow_reset_curves/fault_0.74s.png)

### 0.75 秒

![对照曲线](survival_narrow_reset_curves/fault_0.75s.png)

### 0.76 秒

![对照曲线](survival_narrow_reset_curves/fault_0.76s.png)

### 0.77 秒

![对照曲线](survival_narrow_reset_curves/fault_0.77s.png)

### 0.78 秒

![对照曲线](survival_narrow_reset_curves/fault_0.78s.png)

### 0.79 秒

![对照曲线](survival_narrow_reset_curves/fault_0.79s.png)

### 0.80 秒

![对照曲线](survival_narrow_reset_curves/fault_0.80s.png)
