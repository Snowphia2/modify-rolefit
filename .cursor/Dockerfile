FROM ccr.ccs.tencentyun.com/autodl-private-cloud/torch:cuda11.8-cudnn8-devel-ubuntu22.04-py310-torch2.1.2

# ═══════════════════════════════════════════════════════════
# AutoDL 初始化脚本
# ═══════════════════════════════════════════════════════════
RUN wget https://cdn.puluter.cn/f/bash/autodl-init.sh && \
    bash autodl-init.sh && \
    rm -f autodl-init.sh

# ═══════════════════════════════════════════════════════════
# 安装开发依赖
# ═══════════════════════════════════════════════════════════
RUN apt-get update && \
    apt-get install -y libmpich-dev tmux && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh
RUN uv pip install ruff ty
# ═══════════════════════════════════════════════════════════
# 配置用户环境（注意：代码将由 agent 后续克隆）
# ═══════════════════════════════════════════════════════════
# 创建非 root 用户（如果基础镜像没有）
RUN if ! id -u ubuntu > /dev/null 2>&1; then \
    useradd -m -s /bin/bash ubuntu && \
    echo "ubuntu ALL=(ALL) NOPASSWD:ALL" >> /etc/sudoers; \
    fi

# 切换到 ubuntu 用户
USER ubuntu
WORKDIR /home/ubuntu

# 配置 bashrc 和 tmux（在正确的用户目录下）
RUN echo 'alias ur="bash run.sh"' >> /home/ubuntu/.bashrc && \
    echo 'set -g prefix C-a          # 设置前缀为 Ctrl+a' >> /home/ubuntu/.tmux.conf && \
    echo 'unbind C-b                # 解绑默认的 Ctrl+b' >> /home/ubuntu/.tmux.conf && \
    echo 'bind C-a send-prefix      # 绑定 Ctrl+a 发送前缀命令' >> /home/ubuntu/.tmux.conf

# 设置默认工作目录（代码会被克隆到这里）
WORKDIR /home/ubuntu