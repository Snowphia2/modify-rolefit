#!/usr/bin/env bash

# ============================================================================
# MultiWalker 可变 Agent 数量课程学习 - 选择性启动脚本
# ============================================================================
# 功能：
# 1. 交互式菜单选择要运行的配置
# 2. 支持命令行参数直接指定配置
# 3. 支持串行/并行执行多个配置
# 4. 支持传递额外的 Hydra 参数
# ============================================================================

set -e  # 遇到错误立即退出

# ============================================================================
# 配置区
# ============================================================================

# 脚本所在目录（自动推断）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 可用的配置文件（自动检测）
declare -A CONFIGS
CONFIGS=(
    ["n2"]="config_n2.py"
    ["n5"]="config_n5.py"
    ["n6"]="config_n6.py"
    ["n7"]="config_n7.py"
    ["n8"]="config_n8.py"
    ["n9"]="config_n9.py"
)

# 配置顺序（用于菜单显示）
CONFIG_ORDER=("n2" "n5" "n6" "n7" "n8" "n9")

# ============================================================================
# 辅助函数
# ============================================================================

# 颜色输出
color_echo() {
    local color=$1
    shift
    case $color in
        red)    echo -e "\033[31m$*\033[0m" ;;
        green)  echo -e "\033[32m$*\033[0m" ;;
        yellow) echo -e "\033[33m$*\033[0m" ;;
        blue)   echo -e "\033[34m$*\033[0m" ;;
        *)      echo "$*" ;;
    esac
}

# 打印标题
print_header() {
    echo ""
    color_echo blue "════════════════════════════════════════════════════════════════"
    color_echo blue "  $1"
    color_echo blue "════════════════════════════════════════════════════════════════"
    echo ""
}

# 显示使用说明
show_usage() {
    cat << EOF
使用方法:
  $0 [选项] [配置名称...]

选项:
  -h, --help              显示此帮助信息
  -a, --all               运行所有配置
  -p, --parallel          并行运行多个配置（默认：串行）
  -m, --mode MODE         指定运行模式（train/eval/render，默认：train）
  -- [HYDRA_ARGS...]      传递额外的 Hydra 参数

配置名称:
  n2, n5, n6, n7, n8, n9  (对应不同的 n_walkers 值)

示例:
  $0                      # 交互式选择
  $0 n2                   # 运行 n2 配置
  $0 n2 n5 n6            # 串行运行 n2, n5, n6
  $0 -p n2 n5 n6         # 并行运行 n2, n5, n6
  $0 -a                   # 运行所有配置
  $0 n2 -- mode=EVAL      # 运行 n2 配置，覆盖 mode 为 EVAL
  $0 n2 -- env_cfg.position_noise=true  # 运行 n2，启用位置噪声

EOF
}

# 检查配置是否存在
check_config() {
    local config_name=$1
    if [[ ! -v CONFIGS[$config_name] ]]; then
        color_echo red "❌ 错误: 配置 '$config_name' 不存在"
        echo "可用配置: ${!CONFIGS[@]}"
        return 1
    fi
    
    local config_file="${CONFIGS[$config_name]}"
    if [[ ! -f "$config_file" ]]; then
        color_echo red "❌ 错误: 配置文件 '$config_file' 不存在"
        return 1
    fi
    
    return 0
}

# 运行单个配置
run_config() {
    local config_name=$1
    shift
    local extra_args=("$@")
    
    local config_file="${CONFIGS[$config_name]}"
    
    print_header "运行配置: $config_name ($config_file)"
    
    color_echo yellow "⚙️  配置: $config_name"
    color_echo yellow "📄 文件: $config_file"
    
    if [[ ${#extra_args[@]} -gt 0 ]]; then
        color_echo yellow "🔧 额外参数: ${extra_args[*]}"
    fi
    
    echo ""
    
    # 构建运行命令
    local cmd="uv run python $config_file"
    if [[ ${#extra_args[@]} -gt 0 ]]; then
        cmd="$cmd ${extra_args[*]}"
    fi
    
    color_echo green "▶️  执行: $cmd"
    echo ""
    
    # 执行命令
    if eval "$cmd"; then
        color_echo green "✅ 配置 $config_name 运行成功"
    else
        color_echo red "❌ 配置 $config_name 运行失败 (退出码: $?)"
        return 1
    fi
}

# 显示交互式菜单
show_menu() {
    print_header "MultiWalker 可变 Agent 数量课程学习 - 配置选择"
    
    echo "可用配置:"
    echo ""
    
    local idx=1
    for config_name in "${CONFIG_ORDER[@]}"; do
        local config_file="${CONFIGS[$config_name]}"
        printf "  %d) %-4s - %s\n" $idx "$config_name" "$config_file"
        ((idx++))
    done
    
    echo ""
    echo "  a) 全部运行（串行）"
    echo "  p) 全部运行（并行）"
    echo "  q) 退出"
    echo ""
}

# 交互式选择
interactive_select() {
    while true; do
        show_menu
        read -p "请选择配置 (输入数字/名称/a/p/q，多个用空格分隔): " -a selections
        
        if [[ ${#selections[@]} -eq 0 ]]; then
            continue
        fi
        
        # 处理特殊选项
        case "${selections[0]}" in
            q|Q)
                color_echo yellow "👋 退出"
                exit 0
                ;;
            a|A)
                color_echo green "✅ 将串行运行所有配置"
                return 0  # 返回主流程，使用 CONFIG_ORDER
                ;;
            p|P)
                color_echo green "✅ 将并行运行所有配置"
                PARALLEL_MODE=true
                return 0
                ;;
        esac
        
        # 解析选择
        local selected_configs=()
        local all_valid=true
        
        for selection in "${selections[@]}"; do
            # 尝试作为数字解析
            if [[ "$selection" =~ ^[0-9]+$ ]]; then
                local idx=$((selection - 1))
                if [[ $idx -ge 0 && $idx -lt ${#CONFIG_ORDER[@]} ]]; then
                    selected_configs+=("${CONFIG_ORDER[$idx]}")
                else
                    color_echo red "❌ 无效的序号: $selection"
                    all_valid=false
                    break
                fi
            # 尝试作为配置名称解析
            elif check_config "$selection" 2>/dev/null; then
                selected_configs+=("$selection")
            else
                color_echo red "❌ 无效的配置: $selection"
                all_valid=false
                break
            fi
        done
        
        if $all_valid && [[ ${#selected_configs[@]} -gt 0 ]]; then
            CONFIG_ORDER=("${selected_configs[@]}")
            
            echo ""
            color_echo green "✅ 已选择: ${CONFIG_ORDER[*]}"
            
            # 询问是否并行
            if [[ ${#CONFIG_ORDER[@]} -gt 1 ]]; then
                read -p "是否并行运行? (y/N): " -n 1 -r
                echo
                if [[ $REPLY =~ ^[Yy]$ ]]; then
                    PARALLEL_MODE=true
                fi
            fi
            
            return 0
        fi
        
        echo ""
        color_echo yellow "请重新选择"
        echo ""
        sleep 1
    done
}

# ============================================================================
# 主逻辑
# ============================================================================

# 默认参数
PARALLEL_MODE=false
RUN_ALL=false
INTERACTIVE_MODE=true
SELECTED_CONFIGS=()
EXTRA_ARGS=()

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        -h|--help)
            show_usage
            exit 0
            ;;
        -a|--all)
            RUN_ALL=true
            INTERACTIVE_MODE=false
            shift
            ;;
        -p|--parallel)
            PARALLEL_MODE=true
            shift
            ;;
        -m|--mode)
            EXTRA_ARGS+=("mode=$2")
            shift 2
            ;;
        --)
            shift
            EXTRA_ARGS+=("$@")
            break
            ;;
        -*)
            color_echo red "❌ 未知选项: $1"
            show_usage
            exit 1
            ;;
        *)
            # 配置名称
            if check_config "$1"; then
                SELECTED_CONFIGS+=("$1")
                INTERACTIVE_MODE=false
            else
                exit 1
            fi
            shift
            ;;
    esac
done

# 确定要运行的配置
if $RUN_ALL; then
    SELECTED_CONFIGS=("${CONFIG_ORDER[@]}")
elif $INTERACTIVE_MODE; then
    interactive_select
    SELECTED_CONFIGS=("${CONFIG_ORDER[@]}")
elif [[ ${#SELECTED_CONFIGS[@]} -eq 0 ]]; then
    color_echo red "❌ 错误: 未指定配置"
    show_usage
    exit 1
fi

# 显示执行计划
print_header "执行计划"
echo "配置列表: ${SELECTED_CONFIGS[*]}"
echo "执行模式: $([ "$PARALLEL_MODE" = true ] && echo '并行' || echo '串行')"
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    echo "额外参数: ${EXTRA_ARGS[*]}"
fi
echo ""

# 询问确认（交互模式）
if $INTERACTIVE_MODE; then
    read -p "确认执行? (Y/n): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Nn]$ ]]; then
        color_echo yellow "👋 已取消"
        exit 0
    fi
fi

# 执行配置
print_header "开始执行"

if $PARALLEL_MODE && [[ ${#SELECTED_CONFIGS[@]} -gt 1 ]]; then
    # 并行执行
    color_echo yellow "🚀 并行运行 ${#SELECTED_CONFIGS[@]} 个配置..."
    echo ""
    
    pids=()
    for config_name in "${SELECTED_CONFIGS[@]}"; do
        (
            run_config "$config_name" "${EXTRA_ARGS[@]}"
        ) &
        pids+=($!)
    done
    
    # 等待所有任务完成
    failed=0
    for pid in "${pids[@]}"; do
        if ! wait "$pid"; then
            ((failed++))
        fi
    done
    
    echo ""
    if [[ $failed -eq 0 ]]; then
        color_echo green "🎉 所有配置运行成功！"
    else
        color_echo red "⚠️  有 $failed 个配置运行失败"
        exit 1
    fi
else
    # 串行执行
    for config_name in "${SELECTED_CONFIGS[@]}"; do
        if ! run_config "$config_name" "${EXTRA_ARGS[@]}"; then
            color_echo red "⚠️  停止执行（由于错误）"
            exit 1
        fi
        echo ""
    done
    
    color_echo green "🎉 所有配置运行成功！"
fi

print_header "执行完成"
