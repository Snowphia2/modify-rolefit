# SUMO 环境

SUMO 环境用于交通控制类任务，提供交通流扰动与基础指标统计。

## 关键路径

- Interface：`packages/MMARL/mmarl/framework/envs/sumo/harl/`
- MMARL Hook 环境：`packages/MMARL/mmarl/framework/envs/sumo/mmarl/mmarl_sumo_env.py`
- 配置：`packages/MMARL/mmarl/framework/envs/sumo/mmarl/config.py`

## 已实现 Events

位置：`packages/MMARL/mmarl/framework/envs/sumo/mmarl/events/`

- TrafficSurgeEvent（流量激增）
- LaneCloseEvent（车道关闭）

## 已实现 Metrics

位置：`packages/MMARL/mmarl/framework/envs/sumo/mmarl/metrics/`

- average_speed_metric
- waiting_time_metric
- queue_length_metric
- system_total_waiting_time_metric

## 推荐使用方式

- 通过 playbook 组合 traffic_surge / lane_close 事件。
- 关注等待时间与队列长度作为评估主指标。
