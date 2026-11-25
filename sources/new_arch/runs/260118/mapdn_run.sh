#!/bin/bash

################################################################################
# MAPDN Multi-Scale 批量训练脚本
# 使用 tmux 分会话运行 4 个实验（主实验 2 个 + baseline 2 个）
# 注意：case33 是默认场景，无需单独配置
################################################################################

set -e

# ════════════════════════════════════════════════════════════════════════════
# 配置
# ════════════════════════════════════════════════════════════════════════════

SESSION_PREFIX="mapdn_multi_scale"
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${BASE_DIR}/logs"

# 创建日志目录
mkdir -p "${LOG_DIR}"

# ════════════════════════════════════════════════════════════════════════════
# 实验列表
# ════════════════════════════════════════════════════════════════════════════

declare -a EXPERIMENTS=(
    # 主实验（扩展观测 + 暂态奖励）
    # 注意：case33 是默认场景，无需单独配置
    "mapdn_case141:Main Experiment - case141 (141 nodes, 22 agents)"
    "mapdn_case322:Main Experiment - case322 (322 nodes, 38 agents)"
    
    # Baseline（无扩展观测，无暂态奖励）
    # 注意：case33 baseline 是默认场景，无需单独配置
    "mapdn_case141_baseline:Baseline - case141 (141 nodes, 22 agents)"
    "mapdn_case322_baseline:Baseline - case322 (322 nodes, 38 agents)"
)

# ════════════════════════════════════════════════════════════════════════════
# 函数：启动单个实验
# ════════════════════════════════════════════════════════════════════════════

start_experiment() {
    local exp_name=$1
    local description=$2
    local session_name="${SESSION_PREFIX}_${exp_name}"
    local config_path="${BASE_DIR}/${exp_name}/config.py"
    local log_file="${LOG_DIR}/${exp_name}.log"

    echo "EXP_NAME: ${exp_name}"
    echo "DESCRIPTION: ${description}"
    echo "SESSION_NAME: ${session_name}"
    echo "CONFIG_PATH: ${config_path}"
    echo "LOG_FILE: ${log_file}"
    
    echo "Starting: ${exp_name}"
    echo "  Description: ${description}"
    echo "  Session: ${session_name}"
    echo "  Log: ${log_file}"
    
    # 检查配置文件是否存在
    if [ ! -f "${config_path}" ]; then
        echo "  ERROR: Config file not found: ${config_path}"
        return 1
    fi
    
    # 如果会话已存在，先关闭
    tmux has-session -t "${session_name}" 2>/dev/null && \
        tmux kill-session -t "${session_name}"
    
    # 创建新会话并运行实验
    tmux new-session -d -s "${session_name}" \
        "cd ${BASE_DIR}/../../../.. && \
         uv run python ${config_path} 2>&1 | tee ${log_file}"
    
    echo "  ✓ Started in tmux session: ${session_name}"
    echo ""
}

# ════════════════════════════════════════════════════════════════════════════
# 函数：显示所有会话状态
# ════════════════════════════════════════════════════════════════════════════

show_status() {
    echo "════════════════════════════════════════════════════════════════"
    echo "Active Training Sessions"
    echo "════════════════════════════════════════════════════════════════"
    
    local running_count=0
    local total_count=${#EXPERIMENTS[@]}
    
    for exp_info in "${EXPERIMENTS[@]}"; do
        IFS=':' read -r exp_name description <<< "$exp_info"
        session_name="${SESSION_PREFIX}_${exp_name}"
        
        if tmux has-session -t "${session_name}" 2>/dev/null; then
            echo "✓ ${session_name} - Running"
            running_count=$((running_count + 1))
        else
            echo "✗ ${session_name} - Not running"
        fi
    done
    
    echo "════════════════════════════════════════════════════════════════"
    echo "Summary: ${running_count}/${total_count} experiments running"
    echo "════════════════════════════════════════════════════════════════"
    echo ""
}

# ════════════════════════════════════════════════════════════════════════════
# 函数：停止所有实验
# ════════════════════════════════════════════════════════════════════════════

stop_all() {
    echo "Stopping all experiments..."
    echo ""
    
    for exp_info in "${EXPERIMENTS[@]}"; do
        IFS=':' read -r exp_name description <<< "$exp_info"
        session_name="${SESSION_PREFIX}_${exp_name}"
        
        if tmux has-session -t "${session_name}" 2>/dev/null; then
            tmux kill-session -t "${session_name}"
            echo "  Stopped: ${session_name}"
        fi
    done
    
    echo ""
    echo "All experiments stopped."
}

# ════════════════════════════════════════════════════════════════════════════
# 函数：显示帮助信息
# ════════════════════════════════════════════════════════════════════════════

show_help() {
    cat << EOF
════════════════════════════════════════════════════════════════════════════
MAPDN Multi-Scale Training Script
════════════════════════════════════════════════════════════════════════════

Usage: $0 {start|status|stop|help}

Commands:
  start   - Start all 4 experiments in tmux sessions
  status  - Show status of all experiments
  stop    - Stop all running experiments
  help    - Show this help message

Experiments:
  Main Experiments (with extended obs + transient reward):
    - mapdn_case141 (141 nodes, 22 agents)
    - mapdn_case322 (322 nodes, 38 agents)
    Note: case33 is the default scenario (no separate config needed)
  
  Baseline (without extended obs, without transient reward):
    - mapdn_case141_baseline (141 nodes, 22 agents)
    - mapdn_case322_baseline (322 nodes, 38 agents)
    Note: case33 baseline is the default scenario (no separate config needed)

Monitoring:
  - View logs:    tail -f ${LOG_DIR}/<exp_name>.log
  - Attach tmux:  tmux attach -t ${SESSION_PREFIX}_<exp_name>
  - List tmux:    tmux ls
  
Tmux Keys:
  - Ctrl+B, D: Detach from session (experiment continues)
  - Ctrl+C:    Stop current experiment

Examples:
  # Start all experiments
  $0 start
  
  # Check status
  $0 status
  
  # View case141 main experiment log
  tail -f ${LOG_DIR}/mapdn_case141.log
  
  # Attach to case141 baseline session
  tmux attach -t ${SESSION_PREFIX}_mapdn_case141_baseline
  
  # Stop all
  $0 stop

════════════════════════════════════════════════════════════════════════════
EOF
}

# ════════════════════════════════════════════════════════════════════════════
# 主逻辑
# ════════════════════════════════════════════════════════════════════════════

case "${1:-start}" in
    start)
        echo "════════════════════════════════════════════════════════════════"
        echo "Starting MAPDN Multi-Scale Training"
        echo "Note: case33 is the default scenario (no separate config needed)"
        echo "════════════════════════════════════════════════════════════════"
        echo ""
        
        # 启动所有实验
        for exp_info in "${EXPERIMENTS[@]}"; do
            IFS=':' read -r exp_name description <<< "$exp_info"
            start_experiment "${exp_name}" "${description}"
            sleep 2  # 避免同时启动过多进程
        done
        
        echo "════════════════════════════════════════════════════════════════"
        echo "All experiments started!"
        echo "════════════════════════════════════════════════════════════════"
        echo ""
        show_status
        echo "Useful commands:"
        echo "  - View logs:    tail -f ${LOG_DIR}/<exp_name>.log"
        echo "  - Attach tmux:  tmux attach -t ${SESSION_PREFIX}_<exp_name>"
        echo "  - Show status:  $0 status"
        echo "  - Stop all:     $0 stop"
        echo "  - Help:         $0 help"
        echo ""
        ;;
    
    status)
        show_status
        ;;
    
    stop)
        stop_all
        ;;
    
    help)
        show_help
        ;;
    
    *)
        echo "ERROR: Unknown command: $1"
        echo ""
        echo "Usage: $0 {start|status|stop|help}"
        echo "Run '$0 help' for more information."
        exit 1
        ;;
esac
