#!/usr/bin/env bash

# ============================================================================
# MultiWalker 可变 Agent 数量课程学习 Baseline 训练脚本
# ============================================================================

set -e

# ============================================================================
# 基础配置
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

declare -A CONFIGS
CONFIGS=(
    ["n2"]="config_n2_baseline.py"
    ["n5"]="config_n5_baseline.py"
    ["n6"]="config_n6_baseline.py"
    ["n7"]="config_n7_baseline.py"
    ["n8"]="config_n8_baseline.py"
    ["n9"]="config_n9_baseline.py"
)

CONFIG_ORDER=("n2" "n5" "n6" "n7" "n8" "n9")

# ============================================================================
# 辅助函数
# ============================================================================

show_usage() {
    cat << EOF
使用方法:
  $0                      # 默认并行运行所有 baseline 配置
  $0 n2 n5                # 运行指定 baseline 配置
  $0 -a                   # 并行运行所有 baseline 配置
  $0 -s                   # 串行运行（覆盖默认并行）
  $0 n2 -- mode=EVAL      # 传递 Hydra 参数

可用配置:
  n2, n5, n6, n7, n8, n9
EOF
}

check_config() {
    local config_name=$1
    if [[ ! -v CONFIGS[$config_name] ]]; then
        echo "❌ 配置 '$config_name' 不存在"
        echo "可用配置: ${!CONFIGS[@]}"
        return 1
    fi
    local config_file="${CONFIGS[$config_name]}"
    if [[ ! -f "$config_file" ]]; then
        echo "❌ 配置文件 '$config_file' 不存在"
        return 1
    fi
    return 0
}

run_config() {
    local config_name=$1
    shift
    local extra_args=("$@")
    local config_file="${CONFIGS[$config_name]}"

    echo ""
    echo "════════════════════════════════════════════════════════════════"
    echo "运行 baseline 配置: $config_name ($config_file)"
    echo "════════════════════════════════════════════════════════════════"
    echo ""

    local cmd="uv run python $config_file"
    if [[ ${#extra_args[@]} -gt 0 ]]; then
        cmd="$cmd ${extra_args[*]}"
    fi
    echo "▶️  $cmd"
    echo ""

    eval "$cmd"
}

# ============================================================================
# 参数解析
# ============================================================================

RUN_ALL=true
PARALLEL_MODE=true
SELECTED_CONFIGS=()
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case $1 in
        -h|--help)
            show_usage
            exit 0
            ;;
        -a|--all)
            RUN_ALL=true
            shift
            ;;
        -s|--serial)
            PARALLEL_MODE=false
            shift
            ;;
        --)
            shift
            EXTRA_ARGS+=("$@")
            break
            ;;
        -*)
            echo "❌ 未知选项: $1"
            show_usage
            exit 1
            ;;
        *)
            if check_config "$1"; then
                SELECTED_CONFIGS+=("$1")
                RUN_ALL=false
            else
                exit 1
            fi
            shift
            ;;
    esac
done

if $RUN_ALL; then
    SELECTED_CONFIGS=("${CONFIG_ORDER[@]}")
elif [[ ${#SELECTED_CONFIGS[@]} -eq 0 ]]; then
    echo "❌ 未指定配置"
    show_usage
    exit 1
fi

# ============================================================================
# 执行
# ============================================================================

echo "配置列表: ${SELECTED_CONFIGS[*]}"
echo "执行模式: $([ "$PARALLEL_MODE" = true ] && echo '并行' || echo '串行')"
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    echo "额外参数: ${EXTRA_ARGS[*]}"
fi

if $PARALLEL_MODE && [[ ${#SELECTED_CONFIGS[@]} -gt 1 ]]; then
    pids=()
    for config_name in "${SELECTED_CONFIGS[@]}"; do
        (
            run_config "$config_name" "${EXTRA_ARGS[@]}"
        ) &
        pids+=($!)
    done

    failed=0
    for pid in "${pids[@]}"; do
        if ! wait "$pid"; then
            ((failed++))
        fi
    done

    if [[ $failed -ne 0 ]]; then
        echo "❌ 有 $failed 个配置运行失败"
        exit 1
    fi
else
    for config_name in "${SELECTED_CONFIGS[@]}"; do
        run_config "$config_name" "${EXTRA_ARGS[@]}"
    done
fi

echo ""
echo "✅ Baseline 训练启动完成"
