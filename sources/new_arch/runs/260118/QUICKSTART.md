# SUMO Multi-Scale 快速启动指南

## 一键启动所有实验

```bash
cd /root/proj/2512-mmarl/sources/new_arch/runs/260118
./run.sh start
```

这将启动 6 个实验：
- 主实验 3 个（2x2, 3x3, 4x4 - 带扩展观测和暂态奖励）
- Baseline 3 个（2x2, 3x3, 4x4 - 仅原始观测和奖励）

## 监控训练

```bash
# 查看状态
./run.sh status

# 查看日志
tail -f logs/sumo_2x2.log
tail -f logs/sumo_2x2_baseline.log

# 连接到 tmux 会话
tmux attach -t sumo_multi_scale_sumo_2x2
```

## 停止训练

```bash
./run.sh stop
```

## 详细文档

- [README.md](README.md) - 完整使用指南
- [run.sh help](run.sh) - 脚本帮助信息
