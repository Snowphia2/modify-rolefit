---
title: detectors/velocity_zero_bias_detector.py 说明
---

# detectors/velocity_zero_bias_detector.py

## 数学公式
角速度均值：

$$
\bar{\omega} = \frac{1}{W}\sum_{i=t-W+1}^{t}\omega_i
$$

零偏置判定：

$$
|\bar{\omega}| \le \tau_{\text{bias}}
$$

崩溃判定：

$$
\theta_t \notin [\theta_{\min}, \theta_{\max}]
\;\; \lor \;\;
|\bar{\omega}| > \tau_{\text{collapse}}
\;\; \lor \;\;
\Delta\theta > \tau_{\text{trend\_diverge}}
$$

## 实现思路
1. 若窗口不足，返回 `initializing`。  
2. 计算窗口统计量（度制）。  
3. 先做崩溃判定；命中则返回 `collapse`。  
4. 仅以速度零偏置作为稳态条件，否则 `transient`。  

## 变量说明
- `stats.angular_velocity_mean_abs`：$|\bar{\omega}|$（度/秒）。  
- `velocity_zero_bias`：速度零偏置信号。  
- `phase`：最终相位输出。  

## 对应配置字段
- `velocity_bias_threshold_deg`：$\tau_{\text{bias}}$  
- `delta_collapse_deg`：$\tau_{\text{collapse}}$  
- `trend_threshold_deg`：$\tau_{\text{trend\_diverge}}$  
- `safe_range_deg`：$[\theta_{\min}, \theta_{\max}]$
