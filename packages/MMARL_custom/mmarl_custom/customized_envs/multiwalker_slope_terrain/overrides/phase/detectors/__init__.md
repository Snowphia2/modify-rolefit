---
title: detectors/__init__.py 说明
---

# detectors/__init__.py

## 作用
用于导出稳态检测器集合，便于上层统一导入。

## 导出列表
- `TrendSteadyDetector`：趋势平稳检测器  
- `EnergySteadyDetector`：能量/波动一致性检测器  
- `VelocityZeroBiasDetector`：速度零偏置检测器  
- `CombinedSteadyDetector`：组合稳态检测器（含持续性）

## 设计说明
此文件不包含算法逻辑，仅提供聚合导出，避免上层多处重复引用路径。
