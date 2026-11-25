#!/bin/bash
# ════════════════════════════════════════════════════════════════════════════
# 消融实验启动脚本
#
# 运行四种奖励模式和观测维度组合：
#   1. pettingzoo_original + baseline_compatible_obs=True  (原始 reward + 原始 obs)
#   2. pettingzoo_original + baseline_compatible_obs=False (原始 reward + 扩展 obs)
#   3. phase_reward + baseline_compatible_obs=False        (阶段化 reward + 扩展 obs)
#   4. phase_reward + w/o disturb obs                     (阶段化 reward + 精简扩展 obs)
#
# 使用方法：
#   ./run_ablation.sh        # 运行所有消融实验
#   ./run_ablation.sh 1      # 只运行消融 1
#   ./run_ablation.sh 2      # 只运行消融 2
#   ./run_ablation.sh 3      # 只运行消融 3
#   ./run_ablation.sh 4      # 只运行消融 4
# ════════════════════════════════════════════════════════════════════════════

set -e

cd "$(dirname "$0")/../../../../.."

# 统一的 group 名称，便于在 wandb 中对比
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
WANDB_GROUP="ablation_260105_${TIMESTAMP}"

BASE_CMD="uv run python -m sources.new_arch.runs.260105.transient_continuous_ablation.config mode=TRAIN"

run_ablation_1() {
    echo "════════════════════════════════════════════════════════════════"
    echo "消融 1：原始 reward + 原始 obs (pettingzoo_original)"
    echo "════════════════════════════════════════════════════════════════"
    $BASE_CMD \
        env_cfg.reward_mode=pettingzoo_original \
        env_cfg.baseline_compatible_obs=true \
        wandb.group="$WANDB_GROUP" \
        wandb.name="pettingzoo_original_baseline_obs" \
        wandb.tags='[ablation,pettingzoo_original,baseline_obs]'
}

run_ablation_2() {
    echo "════════════════════════════════════════════════════════════════"
    echo "消融 2：原始 reward + 扩展 obs (pettingzoo_original)"
    echo "════════════════════════════════════════════════════════════════"
    $BASE_CMD \
        env_cfg.reward_mode=pettingzoo_original \
        env_cfg.baseline_compatible_obs=false \
        wandb.group="$WANDB_GROUP" \
        wandb.name="pettingzoo_original_extended_obs" \
        wandb.tags='[ablation,pettingzoo_original,extended_obs]'
}

run_ablation_3() {
    echo "════════════════════════════════════════════════════════════════"
    echo "消融 3：阶段化 reward + 扩展 obs (phase_reward)"
    echo "════════════════════════════════════════════════════════════════"
    $BASE_CMD \
        env_cfg.reward_mode=phase_reward \
        env_cfg.baseline_compatible_obs=false \
        wandb.group="$WANDB_GROUP" \
        wandb.name="phase_reward_extended_obs" \
        wandb.tags='[ablation,phase_reward,extended_obs]'
}

run_ablation_4() {
    echo "════════════════════════════════════════════════════════════════"
    echo "消融 4：阶段化 reward + 精简扩展 obs (w/o disturb)"
    echo "════════════════════════════════════════════════════════════════"
    uv run python -m sources.new_arch.runs.260105.transient_continuous_ablation.config_wo_disturb mode=TRAIN \
        wandb.group="$WANDB_GROUP" \
        wandb.name="phase_reward_wo_disturb_obs" \
        wandb.tags='[ablation,phase_reward,wo_disturb_obs]'
}

case "${1:-all}" in
    1)
        run_ablation_1
        ;;
    2)
        run_ablation_2
        ;;
    3)
        run_ablation_3
        ;;
    4)
        run_ablation_4
        ;;
    all)
        run_ablation_1 &
        run_ablation_2 &
        run_ablation_3 &
        run_ablation_4 &
        wait  # 等待所有后台任务完成
        ;;
    *)
        echo "Usage: $0 [1|2|3|4|all]"
        exit 1
        ;;
esac

