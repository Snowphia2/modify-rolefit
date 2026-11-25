---
title: detectors/trend_steady_detector.py 说明
---

# detectors/trend_steady_detector.py

## 数学公式
窗口角度趋势：

$$
\Delta\theta = |\theta_t - \theta_{t-W+1}|
$$

趋势平稳判定：

$$
\Delta\theta \le \tau_{\text{trend\_stable}}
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
3. 先做崩溃判定；命中则直接返回 `collapse`。  
4. 仅根据趋势平稳条件输出 `steady`，否则 `transient`。  

## 变量说明
- `stats.angle_trend`：$\Delta\theta$，窗口首尾角度差。  
- `trend_stable`：趋势平稳布尔信号。  
- `flags.out_of_bounds / high_velocity / trend_diverging`：崩溃信号。  
- `phase`：最终相位输出（`steady/transient/collapse/initializing`）。  

## 对应配置字段
- `trend_stable_threshold_deg`：$\tau_{\text{trend\_stable}}$  
- `trend_threshold_deg`：$\tau_{\text{trend\_diverge}}$  
- `delta_collapse_deg`：$\tau_{\text{collapse}}$  
- `safe_range_deg`：$[\theta_{\min}, \theta_{\max}]$
