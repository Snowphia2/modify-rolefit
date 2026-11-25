#!/bin/bash
# ════════════════════════════════════════════════════════════════════════════
# MAPDN Curriculum 消融实验启动脚本
#
# 运行两种消融实验：
#   1. w/o phase：去掉 phase indicator 和 phase reward（保留 voltage 和 dv 观测）
#   2. w/o transient obs：去掉暂态观测（voltage 和 dv），只保留 phase
#
# 使用方法：
#   ./run_ablation.sh        # 运行所有消融实验
#   ./run_ablation.sh 1      # 只运行消融 1（w/o phase）
#   ./run_ablation.sh 2      # 只运行消融 2（w/o transient obs）
# ════════════════════════════════════════════════════════════════════════════

set -e

cd "$(dirname "$0")/../../../../.."

# 统一的 group 名称，便于在 wandb 中对比
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
WANDB_GROUP="ablation_mapdn_curriculum_${TIMESTAMP}"

run_ablation_1() {
    echo "════════════════════════════════════════════════════════════════"
    echo "消融 1：W/O Phase（去掉 phase indicator 和 phase reward）"
    echo "════════════════════════════════════════════════════════════════"
    uv run python -m sources.new_arch.runs.260116.mapdn_curriculum_ablation.config_wo_phase mode=TRAIN \
        wandb.group="$WANDB_GROUP" \
        wandb.name="wo_phase" \
        wandb.tags='[ablation,mapdn_curriculum,wo_phase]'
}

run_ablation_2() {
    echo "════════════════════════════════════════════════════════════════"
    echo "消融 2：W/O Transient Obs（去掉暂态观测，只保留 phase）"
    echo "════════════════════════════════════════════════════════════════"
    uv run python -m sources.new_arch.runs.260116.mapdn_curriculum_ablation.config_wo_transient_obs mode=TRAIN \
        wandb.group="$WANDB_GROUP" \
        wandb.name="wo_transient_obs" \
        wandb.tags='[ablation,mapdn_curriculum,wo_transient_obs]'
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
