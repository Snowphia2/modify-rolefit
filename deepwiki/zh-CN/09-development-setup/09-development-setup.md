# 开发环境搭建

<details>
<summary>相关源文件</summary>

以下文件被用作生成此 wiki 页面的上下文：

- [.cursor/Dockerfile](/.cursor/Dockerfile)
- [.cursor/environment.json](/.cursor/environment.json)
- [Dockerfile](/Dockerfile)
- [configure_env.sh](/configure_env.sh)
- [pyproject.toml](/pyproject.toml)
- [uv.lock](/uv.lock)

</details>



## 目的与范围

本文档提供为 MMARL 框架搭建开发环境的说明。内容涵盖依赖安装、环境配置，以及本地与容器化部署的初始设置。

有关工作区组织与依赖管理的详细信息，请参见 [Workspace and Dependencies](#9.1)。有关开发工具配置与编码规范，请参见 [Development Tools and Standards](#9.2)。

---

## 前置条件

### 系统要求

该框架要求 **Python 3.11 或 3.12**（不支持 3.13+），如 [/pyproject.toml#L6](/pyproject.toml#L6) 所示。代码库主要在 Linux（Ubuntu 22.04）与 macOS 平台上测试。

### 必需软件

| 软件 | 最低版本 | 用途 |
|----------|----------------|---------|
| Python | 3.11 或 3.12 | 运行时环境 |
| uv | 最新 | 快速的 Python 包管理器 |
| Git | 任意较新版本 | 仓库管理 |
| SUMO | ≥1.24.0 | 交通仿真 |
| 系统库 | - | OpenGL、GLUT、MPI 头文件 |

来源：[/pyproject.toml#L6](/pyproject.toml#L6), [/pyproject.toml#L44](/pyproject.toml#L44)

---

## 安装方式

### 本地安装

该框架使用 `uv` 作为其包管理器。完整搭建通过一个脚本自动完成：

```bash
# Clone the repository
git clone https://github.com/iTechs-MARL/2512-mmarl.git
cd 2512-mmarl

# Run the automated setup script
bash configure_env.sh
```

搭建脚本 [/configure_env.sh#L1](/configure_env.sh#L1) 会按顺序执行五个主要操作。

来源：[/configure_env.sh#L1](/configure_env.sh#L1)

### Docker 部署

对于容器化环境，使用提供的 Dockerfile：

```bash
# Build the image
docker build -f .cursor/Dockerfile -t mmarl-dev .

# Run the container with GPU support
docker run -it --gpus all mmarl-dev
```

基础镜像 [/.cursor/Dockerfile#L1](/.cursor/Dockerfile#L1) 预装了 Ubuntu 22.04、CUDA 11.8、cuDNN 8 和 PyTorch 2.1.2。

来源：[/.cursor/Dockerfile#L1](/.cursor/Dockerfile#L1), [/Dockerfile#L1](/Dockerfile#L1)

---

## 搭建流程图

```mermaid
sequenceDiagram
    participant Dev as "Developer"
    participant Script as "configure_env.sh"
    participant UV as "uv"
    participant APT as "apt-get"
    participant Drive as "Google Drive"
    
    Dev->>Script: bash configure_env.sh
    
    rect rgb(240, 240, 240)
        Note over Script,UV: Step 1: Python Dependencies
        Script->>UV: uv sync
        UV->>UV: Read pyproject.toml
        UV->>UV: Read uv.lock
        UV->>UV: Create .venv/
        UV->>UV: Install ~50 packages
        UV-->>Script: Dependencies ready
    end
    
    rect rgb(240, 240, 240)
        Note over Script: Step 2: Patch PettingZoo
        Script->>Script: sed -i '60,62 s/^/# /' warnings
    end
    
    rect rgb(240, 240, 240)
        Note over Script,APT: Step 3: Install SUMO
        Script->>APT: apt update
        Script->>APT: add-apt-repository ppa:sumo/stable
        Script->>APT: apt install sumo sumo-tools
        APT-->>Script: SUMO 1.24.0+ installed
        Script->>Script: export SUMO_HOME=/usr/share/sumo
    end
    
    rect rgb(240, 240, 240)
        Note over Script,Drive: Step 4: Download MAPDN Data
        Script->>Script: mkdir MAPDN/data/
        Script->>Drive: gdown voltage_control_data.zip
        Drive-->>Script: ~100MB downloaded
        Script->>Script: unzip and organize
    end
    
    rect rgb(240, 240, 240)
        Note over Script,APT: Step 5: Graphics Libraries
        Script->>APT: apt install freeglut3-dev python3-opengl
        APT-->>Script: OpenGL ready
    end
    
    Script-->>Dev: Environment ready
```

来源：[/configure_env.sh#L1](/configure_env.sh#L1)

---

## 工作区结构

该仓库采用 **monorepo** 结构，在 [/pyproject.toml#L61](/pyproject.toml#L61) 中定义了多个工作区成员：

```mermaid
graph TB
    Root["mw_skill<br/>(root package)"]
    
    subgraph "Workspace Members"
        HARL["harl<br/>packages/HARL"]
        SUMO["sumo_rl<br/>packages/SUMO"]
        MAPDN["mapdn<br/>packages/MAPDN"]
        MMARL["mmarl<br/>packages/MMARL"]
        MCustom["mmarl_custom<br/>packages/MMARL_custom"]
        Logger["common_logger<br/>packages/COMMON_LOGGER"]
        OC["overcooked_ai<br/>packages/overcooked_ai"]
    end
    
    Root -->|workspace dependency| HARL
    Root -->|workspace dependency| SUMO
    Root -->|workspace dependency| MAPDN
    Root -->|workspace dependency| MMARL
    Root -->|workspace dependency| MCustom
    Root -->|workspace dependency| Logger
    Root -->|workspace dependency| OC
    
    MMARL -.->|depends on| HARL
    MCustom -.->|depends on| MMARL
```

工作区成员通过 `tool.uv.sources` [/pyproject.toml#L52](/pyproject.toml#L52) 进行链接，使跨包开发无需发布到 PyPI。每个工作区成员都有自己的 `pyproject.toml`，并且可以独立开发。

来源：[/pyproject.toml#L52](/pyproject.toml#L52)

---

## 依赖类别

### 核心框架依赖

主要依赖按用途组织 [/pyproject.toml#L7](/pyproject.toml#L7)：

| 类别 | 包 | 版本 | 用途 |
|----------|----------|---------|---------|
| **配置** | `hydra-core` | ≥1.3.2 | 分层配置管理 |
| | `omegaconf` | ≥2.3.0 | 动态配置对象 |
| | `pyyaml` | ≥5.3.1 | YAML 解析 |
| **实验跟踪** | `wandb` | ≥0.18.7 | 主要指标记录 |
| | `tensorboard` | ≥2.2.1 | TensorBoard 集成 |
| | `neptune` | ≥1.14.0 | 备选跟踪 |
| | `swanlab` | ≥0.6.3 | 备选跟踪 |
| **RL 环境** | `pettingzoo` | ==1.24.3 | 多智能体 API（固定版本） |
| | `supersuit` | ≥3.9.3 | Env 封装器 |
| **深度学习** | `torch` | 最新 | 神经网络 |
| **CLI/显示** | `rich` | ≥13.9.4 | 终端格式化 |
| | `simple-term-menu` | ≥1.6.6 | 交互式选择 |
| **渲染** | `imageio` | ≥2.35.1 | 图像/视频 I/O |
| | `moviepy` | ≥1.0.3 | 视频编辑 |
| | `matplotlib` | ≥3.7.5 | 绘图 |
| **工具** | `dacite` | ≥1.9.2 | Dataclass 转换 |
| | `python-dotenv` | ≥1.0.1 | 环境变量 |
| | `openpyxl` | ≥3.1.5 | Excel 文件生成 |

来源：[/pyproject.toml#L7](/pyproject.toml#L7)

### 工作区包角色

| 包 | 位置 | 角色 |
|---------|----------|------|
| `harl` | `packages/HARL` | 算法实现（MAPPO、HAPPO、HASAC 等） |
| `sumo_rl` | `packages/SUMO` | SUMO 交通仿真器绑定 |
| `mapdn` | `packages/MAPDN` | 电网电压控制环境 |
| `mmarl` | `packages/MMARL` | 核心框架（hooks、入口点、配置） |
| `mmarl_custom` | `packages/MMARL_custom` | 特定环境实现 |
| `common_logger` | `packages/COMMON_LOGGER` | 共享日志工具 |
| `overcooked_ai` | `packages/overcooked_ai` | 协作烹饪环境 |

来源：[/pyproject.toml#L52](/pyproject.toml#L52)

---

## PyPI 镜像配置

该项目使用 **CERNET 镜像**以加快中国境内下载速度 [/pyproject.toml#L72](/pyproject.toml#L72)：

```toml
[[tool.uv.index]]
url = "https://mirrors.cernet.edu.cn/pypi/web/simple"
default = true
```

**对于中国境外用户**：从 `pyproject.toml` 中移除此部分以使用默认 PyPI 索引，或配置你偏好的镜像。

来源：[/pyproject.toml#L72](/pyproject.toml#L72)

---

## 环境特定组件

### SUMO 安装

SUMO 交通仿真器需要在系统层面安装 [/configure_env.sh#L9](/configure_env.sh#L9)：

```bash
# Add SUMO stable PPA (Ubuntu/Debian)
export DEBIAN_FRONTEND=noninteractive
add-apt-repository ppa:sumo/stable -y
apt-get update
apt-get install sumo sumo-tools sumo-doc -y

# Configure environment variables
echo 'export SUMO_HOME="/usr/share/sumo"' >> ~/.bashrc
echo 'export LIBSUMO_AS_TRACI=1' >> ~/.bashrc
source ~/.bashrc
```

**要点**：
- `SUMO_HOME` 必须指向 SUMO 安装目录
- `LIBSUMO_AS_TRACI=1` 启用 C++ API（比 TraCI 更快）
- 为兼容 `libsumo`，需要版本 ≥1.24.0

来源：[/configure_env.sh#L9](/configure_env.sh#L9), [/pyproject.toml#L44](/pyproject.toml#L44)

### MAPDN 数据准备

MAPDN 环境需要 IEEE 电网测试用例数据 [/configure_env.sh#L22](/configure_env.sh#L22)：

```bash
mkdir -p packages/MAPDN/mapdn/environments/var_voltage_control/data
cd packages/MAPDN/mapdn/environments/var_voltage_control/data

# Download from Google Drive (~100MB)
uv run gdown https://drive.google.com/file/d/1-GGPBSolVjX1HseJVblNY3KoTqfblmLh/view?usp=sharing --fuzzy

# Extract and organize
unzip voltage_control_data.zip
mv voltage_control_data/* .
rm voltage_control_data.zip
```

这会下载约 **60 个 IEEE 测试用例**（case33、case141、case322 等），用于电压控制实验。来源：[/configure_env.sh#L22](/configure_env.sh#L22)

### 图形依赖

环境渲染和视频生成所必需 [/configure_env.sh#L31](/configure_env.sh#L31)：

```bash
DEBIAN_FRONTEND=noninteractive apt install freeglut3-dev python3-opengl -y
```

**用于**：
- `MultiWalkerEnvInterface` - BipedalWalker 物理可视化
- `OvercookedInterface` - 网格世界渲染  
- 从 episode 轨迹生成视频

来源：[/configure_env.sh#L31](/configure_env.sh#L31)

---

## 验证步骤

运行 `configure_env.sh` 后，验证安装：

```bash
# 1. Activate virtual environment
source .venv/bin/activate

# 2. Check Python version
python --version
# Expected: Python 3.11.x or 3.12.x

# 3. Verify SUMO installation
echo $SUMO_HOME
# Expected: /usr/share/sumo

sumo --version
# Expected: Eclipse SUMO sumo Version 1.24.0 or higher

# 4. Verify workspace packages
uv pip list | grep -E "(harl|mmarl|mapdn|sumo-rl)"
# Expected: All workspace packages listed

# 5. Test framework import
python -c "from mmarl.core import MMARLEnv; print('✓ MMARL imports successfully')"
# Expected: ✓ MMARL imports successfully

# 6. Verify MAPDN data
ls packages/MAPDN/mapdn/environments/var_voltage_control/data/
# Expected: case33/, case141/, case322/, etc.
```

来源：[/configure_env.sh#L1](/configure_env.sh#L1), [/pyproject.toml#L6](/pyproject.toml#L6)

---

## 常见问题与解决方案

### 问题 1：Python 版本不匹配

**症状**：`uv sync` 失败并提示 “requires-python not satisfied”

**解决方案**：安装 Python 3.11 或 3.12 [/pyproject.toml#L6](/pyproject.toml#L6)

```bash
# Ubuntu/Debian
sudo apt install python3.11 python3.11-venv python3.11-dev

# macOS
brew install python@3.11
```

### 问题 2：未找到 SUMO 路径

**症状**：运行 SUMO 环境时出现 ImportError

**解决方案**：确保已设置 `$SUMO_HOME` [/configure_env.sh#L18](/configure_env.sh#L18)

```bash
# Check if set
echo $SUMO_HOME

# If empty, add to bashrc
echo 'export SUMO_HOME="/usr/share/sumo"' >> ~/.bashrc
echo 'export LIBSUMO_AS_TRACI=1' >> ~/.bashrc
source ~/.bashrc
```

### 问题 3：MAPDN 数据下载失败

**症状**：`gdown` 命令失败或超时 [/configure_env.sh#L26](/configure_env.sh#L26)

**解决方案**：使用显式输出路径重试

```bash
cd packages/MAPDN/mapdn/environments/var_voltage_control/data
uv run gdown --fuzzy --output voltage_control_data.zip \
  "https://drive.google.com/file/d/1-GGPBSolVjX1HseJVblNY3KoTqfblmLh"
```

### 问题 4：OpenGL 渲染错误

**症状**：“GLXBadFBConfig” 或类似 OpenGL 错误

**解决方案**：安装额外的图形库 [/configure_env.sh#L31](/configure_env.sh#L31)

```bash
# For standard systems
sudo apt install libgl1-mesa-glx libglib2.0-0

# For headless servers
sudo apt install xvfb
export DISPLAY=:0
Xvfb :0 -screen 0 1024x768x24 > /dev/null 2>&1 &
```

来源：[/configure_env.sh#L31](/configure_env.sh#L31)

---

## Docker 专用配置

### 基础镜像与预装工具

Docker 镜像 [/.cursor/Dockerfile#L1](/.cursor/Dockerfile#L1) 基于 AutoDL PyTorch 镜像，并包含：

```dockerfile
FROM ccr.ccs.tencentyun.com/autodl-private-cloud/torch:cuda11.8-cudnn8-devel-ubuntu22.04-py310-torch2.1.2
```

**预装组件**：
- Ubuntu 22.04
- CUDA 11.8 + cuDNN 8
- PyTorch 2.1.2
- MPICH 开发库 [/.cursor/Dockerfile#L14](/.cursor/Dockerfile#L14)
- tmux 终端复用器 [/.cursor/Dockerfile#L14](/.cursor/Dockerfile#L14)
- 通过 uv 安装的 ruff 与 ty [/.cursor/Dockerfile#L19](/.cursor/Dockerfile#L19)

来源：[/.cursor/Dockerfile#L1](/.cursor/Dockerfile#L1)

### 用户配置

Dockerfile 创建了一个非 root 的 `ubuntu` 用户 [/.cursor/Dockerfile#L24](/.cursor/Dockerfile#L24)：

```dockerfile
RUN useradd -m -s /bin/bash ubuntu && \
    echo "ubuntu ALL=(ALL) NOPASSWD:ALL" >> /etc/sudoers
USER ubuntu
WORKDIR /home/ubuntu
```

自定义配置 [/.cursor/Dockerfile#L34](/.cursor/Dockerfile#L34)：
- Bash alias：`alias ur="bash run.sh"`
- tmux 前缀：从 `Ctrl+b` 改为 `Ctrl+a`

来源：[/.cursor/Dockerfile#L24](/.cursor/Dockerfile#L24)

### 卷挂载

挂载本地目录以实现持久化存储：

```bash
docker run -it --gpus all \
  -v $(pwd):/home/ubuntu/2512-mmarl \
  -v /path/to/results:/home/ubuntu/results \
  -v /path/to/logs:/home/ubuntu/logs \
  mmarl-dev
```

来源：[/.cursor/Dockerfile#L1](/.cursor/Dockerfile#L1), [/.cursor/environment.json#L1](/.cursor/environment.json#L1)

---

## 锁文件管理

`uv.lock` 文件 [/uv.lock#L1](/uv.lock#L1) 固定精确的依赖版本以保证可复现性：

```toml
version = 1
revision = 2
requires-python = ">=3.11, <3.13"
```

**平台特定解析**：锁文件包含针对不同平台的独立解析标记 [/uv.lock#L4](/uv.lock#L4)：
- Linux x86_64 和 aarch64
- macOS（darwin）
- Windows

**最佳实践**：
- ✅ 将 `uv.lock` 提交到版本控制
- ✅ 拉取更新后运行 `uv sync`
- ✅ 运行 `uv lock --upgrade` 以更新所有依赖
- ❌ 不要手动编辑 `uv.lock`

来源：[/uv.lock#L1](/uv.lock#L1)

---

## 快速参考

### 常用命令

```bash
# Sync dependencies after pulling updates
uv sync

# Run a training experiment
uv run -m sources.new_arch.runs.YYMMDD.experiment.config

# Run an evaluation
uv run -m sources.new_arch.runs.YYMMDD.experiment.eval

# Start interactive Python shell
uv run python

# Format code with ruff
uv run ruff format .

# Type check with ty
uv run ty check
```

### 环境变量

| 变量 | 默认值 | 用途 |
|----------|--------------|---------|
| `SUMO_HOME` | `/usr/share/sumo` | SUMO 安装目录 |
| `LIBSUMO_AS_TRACI` | `1` | 使用 libsumo C++ API 代替 TraCI |
| `HYDRA_FULL_ERROR` | `1`（可选） | 显示完整的 Hydra 错误追踪 |
| `DISPLAY` | `:0`（无头） | 用于渲染的 X11 display |

来源：[/configure_env.sh#L18](/configure_env.sh#L18)

### 目录结构

| 路径 | 内容 | 用途 |
|------|----------|---------|
| `.venv/` | 虚拟环境 | 由 `uv sync` 创建 |
| `packages/` | Workspace 成员 | 内部包开发 |
| `sources/` | 实验配置 | 用户自定义实验 |
| `results/` | 训练输出 | Checkpoints、日志、视频 |
| `logs/` | 评估日志 | 指标、CSV、Excel 报告 |

---

## 下一步

完成开发环境搭建后：

1. **探索 Workspace 结构**：阅读 [Workspace and Dependencies](#9.1)，了解详细的包组织方式与使用 `uv` 的依赖管理

2. **配置开发工具**：阅读 [Development Tools and Standards](#9.2)，了解 `ruff` lint、`ty` 类型检查和代码风格指南

3. **理解配置**：查看 [Configuration System](#2.3)，了解基于 Hydra 的分层配置管理

4. **运行首次实验**：查看 [Training Experiments](#6.1)，使用示例命令启动训练运行

5. **评估 Checkpoints**：查看 [Checkpoint Evaluation System](#7)，在不同场景下进行系统化模型测试

来源：[/pyproject.toml#L1](/pyproject.toml#L1), [/configure_env.sh#L1](/configure_env.sh#L1)

---