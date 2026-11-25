---
title: detectors/combined_steady_detector.py 说明
---

# detectors/combined_steady_detector.py

## 数学公式
趋势平稳：

$$
\Delta\theta \le \tau_{\text{trend\_stable}}
$$

能量一致：

$$
\mathrm{Var}(\theta) \le \tau_{\text{var}\_\theta}
\;\; \land \;\;
\mathrm{Var}(\omega) \le \tau_{\text{var}\_\omega}
$$

速度零偏：

$$
|\bar{\omega}| \le \tau_{\text{bias}}
$$

组合稳态与持续性：

$$
s_t = \text{trend\_stable} \land \text{energy\_stable} \land \text{velocity\_zero\_bias}
$$

$$
\sum_{i=t-K+1}^{t} \mathbb{1}(s_i) = K \;\Rightarrow\; \text{steady}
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
1. 若窗口不足，返回 `initializing`（并重置持续性计数）。  
2. 计算窗口统计量（度制）。  
3. 先做崩溃判定；命中则返回 `collapse` 并清零计数。  
4. 计算三项稳态信号并做 AND 组合得到 `steady_raw`。  
5. 通过持续性计数器达到 K 步才输出 `steady`，否则 `transient`。  

## 变量说明
- `trend_stable / energy_stable / velocity_zero_bias`：三项稳态信号。  
- `steady_raw`：三信号 AND 的原始稳态判定。  
- `steady_sustain_count`：连续满足 `steady_raw` 的步数。  
- `steady_sustained`：是否达到持续步数阈值 K。  

## 对应配置字段
- `trend_stable_threshold_deg`：$\tau_{\text{trend\_stable}}$  
- `angle_variance_threshold_deg`：$\tau_{\text{var}\_\theta}$  
- `angular_velocity_variance_threshold_deg`：$\tau_{\text{var}\_\omega}$  
- `velocity_bias_threshold_deg`：$\tau_{\text{bias}}$  
- `steady_sustain_steps`：$K$  
- `delta_collapse_deg`：$\tau_{\text{collapse}}$  
- `trend_threshold_deg`：$\tau_{\text{trend\_diverge}}$  
- `safe_range_deg`：$[\theta_{\min}, \theta_{\max}]$
