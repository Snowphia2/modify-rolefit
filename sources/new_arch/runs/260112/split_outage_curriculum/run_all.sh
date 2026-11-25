#!/bin/bash
# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  Split Outage Curriculum - 批量训练启动脚本                                 ║
# ║  同时启动六个算法的 baseline 训练：                                          ║
# ║    - ADV_MARL, HAPPO, HASAC, MAPPO, MADDPG, Config_Phase_Reward           ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

set -e

MODULE_BASE="sources.new_arch.runs.260112.split_outage_curriculum"

echo "════════════════════════════════════════════════════════════════════"
echo "  启动 Split Outage Curriculum 批量训练"
echo "════════════════════════════════════════════════════════════════════"

# ┌───────────────────────────────────────────────────────────────────────────┐
# │  启动六个训练任务（后台并行运行）                                            │
# └───────────────────────────────────────────────────────────────────────────┘

echo "[1/6] 启动 ADV_MARL Baseline..."
uv run -m "${MODULE_BASE}.adv_marl_baseline" &

# echo "[2/6] 启动 HAPPO Baseline..."
# uv run -m "${MODULE_BASE}.happo_baseline" &

echo "[3/6] 启动 HASAC Baseline..."
uv run -m "${MODULE_BASE}.hasac_baseline" &

echo "[4/6] 启动 MAPPO Baseline..."
uv run -m "${MODULE_BASE}.mappo_baseline" &

echo "[5/6] 启动 MADDPG Baseline..."
uv run -m "${MODULE_BASE}.maddpg_baseline" &

# echo "[6/6] 启动 Config Phase Reward..."
# uv run -m "${MODULE_BASE}.config_phase_reward" &

echo "════════════════════════════════════════════════════════════════════"
echo "  所有训练任务已启动！"
echo "  使用 'jobs' 查看后台任务，'fg %N' 切换到前台"
echo "════════════════════════════════════════════════════════════════════"

# 等待所有后台任务完成
wait

echo "════════════════════════════════════════════════════════════════════"
echo "  所有训练任务已完成！"
echo "════════════════════════════════════════════════════════════════════"
