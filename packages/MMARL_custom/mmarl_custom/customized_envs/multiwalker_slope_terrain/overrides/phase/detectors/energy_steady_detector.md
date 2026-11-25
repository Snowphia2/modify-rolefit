---
title: detectors/energy_steady_detector.py 说明
---

# detectors/energy_steady_detector.py

## 数学公式
角度/角速度方差：

$$
\mathrm{Var}(\theta) = \frac{1}{W}\sum(\theta_i - \bar{\theta})^2,
\quad
\mathrm{Var}(\omega) = \frac{1}{W}\sum(\omega_i - \bar{\omega})^2
$$

能量/波动一致性判定：

$$
\mathrm{Var}(\theta) \le \tau_{\text{var}\_\theta}
\;\; \land \;\;
\mathrm{Var}(\omega) \le \tau_{\text{var}\_\omega}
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
4. 仅以方差一致性作为稳态条件，否则 `transient`。  

## 变量说明
- `flags.angle_var_low`：$\mathrm{Var}(\theta) \le \tau_{\text{var}\_\theta}$  
- `flags.angular_velocity_var_high`：$\mathrm{Var}(\omega) > \tau_{\text{var}\_\omega}$  
- `energy_stable`：能量/波动一致性布尔信号。  
- `phase`：最终相位输出。  

## 对应配置字段
- `angle_variance_threshold_deg`：$\tau_{\text{var}\_\theta}$  
- `angular_velocity_variance_threshold_deg`：$\tau_{\text{var}\_\omega}$  
- `delta_collapse_deg`：$\tau_{\text{collapse}}$  
- `trend_threshold_deg`：$\tau_{\text{trend\_diverge}}$  
- `safe_range_deg`：$[\theta_{\min}, \theta_{\max}]$
