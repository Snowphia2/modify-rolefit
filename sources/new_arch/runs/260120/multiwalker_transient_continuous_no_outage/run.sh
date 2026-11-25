#!/usr/bin/env bash

# ============================================================================
# MultiWalker 无 Outage 连续暂态环境运行脚本
# ============================================================================

set -e  # 遇到错误立即退出

# 脚本所在目录（自动推断）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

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
  $0 [选项] [Hydra 参数...]

选项:
  -h, --help              显示此帮助信息
  -m, --mode MODE        指定运行模式（train/eval/render，默认：train）

示例:
  $0                      # 训练模式（默认）
  $0 -m eval             # 评估模式
  $0 -m render           # 渲染模式
  $0 mode=train          # 使用 Hydra 参数
  $0 env_cfg.reward_mode=pettingzoo_original  # 覆盖配置参数

EOF
}

# 解析命令行参数
MODE="train"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case $1 in
        -h|--help)
            show_usage
            exit 0
            ;;
        -m|--mode)
            MODE="$2"
            shift 2
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

# 显示执行信息
print_header "MultiWalker 无 Outage 连续暂态环境"

color_echo yellow "📄 配置文件: config.py"
color_echo yellow "⚙️  运行模式: $MODE"

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    color_echo yellow "🔧 Hydra 参数: ${EXTRA_ARGS[*]}"
fi

echo ""

# 构建运行命令
cmd="uv run python config.py mode=$MODE"
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    cmd="$cmd ${EXTRA_ARGS[*]}"
fi

color_echo green "▶️  执行: $cmd"
echo ""

# 执行命令
if eval "$cmd"; then
    color_echo green "✅ 运行成功"
else
    color_echo red "❌ 运行失败 (退出码: $?)"
    exit 1
fi

print_header "执行完成"
