#!/bin/bash
# ════════════════════════════════════════════════════════════════════════════
# SUMO Curriculum 消融实验启动脚本
#
# 运行两种消融实验：
#   1. w/o phase：去掉 phase indicator 和 phase reward（保留 t_max 和 dt_max 观测）
#   2. w/o disturb：去掉 disturb observation（t_max 和 dt_max），只保留 phase
#
# 使用方法：
#   ./run_ablation.sh        # 运行所有消融实验
#   ./run_ablation.sh 1      # 只运行消融 1（w/o phase）
#   ./run_ablation.sh 2      # 只运行消融 2（w/o disturb）
# ════════════════════════════════════════════════════════════════════════════

set -e

cd "$(dirname "$0")/../../../../.."

# 统一的 group 名称，便于在 wandb 中对比
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
WANDB_GROUP="ablation_sumo_curriculum_${TIMESTAMP}"

run_ablation_1() {
    echo "════════════════════════════════════════════════════════════════"
    echo "消融 1：W/O Phase（去掉 phase indicator 和 phase reward）"
    echo "════════════════════════════════════════════════════════════════"
    uv run python -m sources.new_arch.runs.260114.sumo_curriculum_ablation.config_wo_phase mode=TRAIN \
        wandb.group="$WANDB_GROUP" \
        wandb.name="wo_phase" \
        wandb.tags='[ablation,sumo_curriculum,wo_phase]'
}

run_ablation_2() {
    echo "════════════════════════════════════════════════════════════════"
    echo "消融 2：W/O Disturb（去掉 disturb observation，只保留 phase）"
    echo "════════════════════════════════════════════════════════════════"
    uv run python -m sources.new_arch.runs.260114.sumo_curriculum_ablation.config_wo_disturb mode=TRAIN \
        wandb.group="$WANDB_GROUP" \
        wandb.name="wo_disturb" \
        wandb.tags='[ablation,sumo_curriculum,wo_disturb]'
}

case "${1:-all}" in
    1)
        run_ablation_1
        ;;
    2)
        run_ablation_2
        ;;
    all)
        run_ablation_1 &
        run_ablation_2 &
        wait  # 等待所有后台任务完成
        ;;
    *)
        echo "Usage: $0 [1|2|all]"
        exit 1
        ;;
esac
