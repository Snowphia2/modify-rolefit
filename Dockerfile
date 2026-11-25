FROM ccr.ccs.tencentyun.com/autodl-private-cloud/torch:cuda11.8-cudnn8-devel-ubuntu22.04-py310-torch2.1.2

# ═══════════════════════════════════════════════════════════
# AutoDL 初始化脚本
# ═══════════════════════════════════════════════════════════
RUN wget https://cdn.puluter.cn/f/bash/autodl-init.sh && \
    bash autodl-init.sh && \
    rm -f autodl-init.sh