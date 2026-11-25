#!/bin/bash
# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  MAPDN Transient 1M - 批量训练启动脚本                                      ║
# ║  同时启动五个算法的 baseline 训练：                                          ║
# ║    - ADV_MARL, HAPPO, HASAC, MAPPO, Config_Phase                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

set -e

MODULE_BASE="sources.new_arch.runs.260113.mapdn_transient_1m"

echo "════════════════════════════════════════════════════════════════════"
echo "  启动 MAPDN Transient 1M 批量训练"
echo "════════════════════════════════════════════════════════════════════"

# ┌───────────────────────────────────────────────────────────────────────────┐
# │  启动五个训练任务（后台并行运行）                                            │
# └───────────────────────────────────────────────────────────────────────────┘

echo "[1/5] 启动 ADV_MARL Baseline..."
uv run -m "${MODULE_BASE}.adv_marl_baseline" &

echo "[2/5] 启动 HAPPO Baseline..."
uv run -m "${MODULE_BASE}.happo_baseline" &

echo "[3/5] 启动 HASAC Baseline..."
uv run -m "${MODULE_BASE}.hasac_baseline" &

echo "[4/5] 启动 MAPPO Baseline..."
uv run -m "${MODULE_BASE}.mappo_baseline" &

echo "[5/5] 启动 Config Phase..."
uv run -m "${MODULE_BASE}.config_phase" &
echo "[6/6] 启动 MADDPG Baseline..."
uv run -m "${MODULE_BASE}.maddpg_baseline" &

echo "════════════════════════════════════════════════════════════════════"
echo "  所有训练任务已启动！"
echo "  使用 'jobs' 查看后台任务，'fg %N' 切换到前台"
echo "════════════════════════════════════════════════════════════════════"

# 等待所有后台任务完成
wait

echo "════════════════════════════════════════════════════════════════════"
echo "  所有训练任务已完成！"
echo "════════════════════════════════════════════════════════════════════"
