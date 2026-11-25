---
title: detectors/base.py 说明
---

# detectors/base.py

## 数学公式（窗口统计）
给定窗口大小 $W$，角度序列 $\theta_{t-W+1:t}$，角速度序列 $\omega_{t-W+1:t}$：

$$
\bar{\theta} = \frac{1}{W}\sum_{i=t-W+1}^{t}\theta_i
$$

$$
\mathrm{Var}(\theta) = \frac{1}{W}\sum_{i=t-W+1}^{t}(\theta_i - \bar{\theta})^2
$$

$$
\bar{\omega} = \frac{1}{W}\sum_{i=t-W+1}^{t}\omega_i,\quad |\bar{\omega}| = \left|\bar{\omega}\right|
$$

$$
\mathrm{Var}(\omega) = \frac{1}{W}\sum_{i=t-W+1}^{t}(\omega_i - \bar{\omega})^2
$$

$$
\Delta\theta = |\theta_t - \theta_{t-W+1}|
$$

## 实现思路
1. 统一计算窗口统计量（角度/角速度统一转为度制）。  
2. 提供基础崩溃信号与调试输出结构，避免子类重复构造。  
3. 提供持续性计数器，支撑组合检测器的时间一致性判定。  

## 变量说明
- `WindowStats.angle_mean`：$\bar{\theta}$，窗口角度均值（度）。  
- `WindowStats.angle_variance`：$\mathrm{Var}(\theta)$，窗口角度方差（度²）。  
- `WindowStats.angular_velocity_mean`：$\bar{\omega}$，窗口角速度均值（度/秒）。  
- `WindowStats.angular_velocity_mean_abs`：$|\bar{\omega}|$。  
- `WindowStats.angular_velocity_variance`：$\mathrm{Var}(\omega)$（度²/秒²）。  
- `WindowStats.angle_trend`：$\Delta\theta$，窗口首尾角度差（度）。  
- `DecisionFlags.out_of_bounds`：$\theta_t$ 是否越界。  
- `DecisionFlags.high_velocity`：$|\bar{\omega}|$ 是否超过崩溃阈值。  
- `DecisionFlags.trend_diverging`：$\Delta\theta$ 是否超过趋势发散阈值。  
- `SustainCounter`：记录连续满足稳态条件的步数。  

## 输出结构
`_build_debug_dict()` 与 `TransientDetector` 的 debug 输出对齐，确保并行对比与可替换性。
