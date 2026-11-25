# Development Setup

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [.cursor/Dockerfile](/.cursor/Dockerfile)
- [.cursor/environment.json](/.cursor/environment.json)
- [Dockerfile](/Dockerfile)
- [configure_env.sh](/configure_env.sh)
- [pyproject.toml](/pyproject.toml)
- [uv.lock](/uv.lock)

</details>



## Purpose and Scope

This document provides instructions for setting up a development environment for the MMARL framework. It covers dependency installation, environment configuration, and initial setup for both local and containerized deployments.

For detailed information about workspace organization and dependency management, see [Workspace and Dependencies](#9.1). For development tool configuration and coding standards, see [Development Tools and Standards](#9.2).

---

## Prerequisites

### System Requirements

The framework requires **Python 3.11 or 3.12** (not 3.13+) as specified in [/pyproject.toml#L6](/pyproject.toml#L6). The codebase is primarily tested on Linux (Ubuntu 22.04) and macOS platforms.

### Required Software

| Software | Minimum Version | Purpose |
|----------|----------------|---------|
| Python | 3.11 or 3.12 | Runtime environment |
| uv | Latest | Fast Python package manager |
| Git | Any recent | Repository management |
| SUMO | ≥1.24.0 | Traffic simulation |
| System libs | - | OpenGL, GLUT, MPI headers |

Sources: [/pyproject.toml#L6](/pyproject.toml#L6), [/pyproject.toml#L44](/pyproject.toml#L44)

---

## Installation Methods

### Local Installation

The framework uses `uv` as its package manager. The complete setup is automated via a single script:

```bash
# Clone the repository
git clone https://github.com/iTechs-MARL/2512-mmarl.git
cd 2512-mmarl

# Run the automated setup script
bash configure_env.sh
```

The setup script [/configure_env.sh#L1](/configure_env.sh#L1) performs five major operations in sequence.

Sources: [/configure_env.sh#L1](/configure_env.sh#L1)

### Docker Deployment

For containerized environments, use the provided Dockerfile:

```bash
# Build the image
docker build -f .cursor/Dockerfile -t mmarl-dev .

# Run the container with GPU support
docker run -it --gpus all mmarl-dev
```

The base image [/.cursor/Dockerfile#L1](/.cursor/Dockerfile#L1) includes Ubuntu 22.04, CUDA 11.8, cuDNN 8, and PyTorch 2.1.2 pre-installed.

Sources: [/.cursor/Dockerfile#L1](/.cursor/Dockerfile#L1), [/Dockerfile#L1](/Dockerfile#L1)

---

## Setup Process Diagram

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

Sources: [/configure_env.sh#L1](/configure_env.sh#L1)

---

## Workspace Structure

The repository uses a **monorepo** structure with multiple workspace members defined in [/pyproject.toml#L61](/pyproject.toml#L61):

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

Workspace members are linked via `tool.uv.sources` [/pyproject.toml#L52](/pyproject.toml#L52), enabling cross-package development without publishing to PyPI. Each workspace member has its own `pyproject.toml` and can be developed independently.

Sources: [/pyproject.toml#L52](/pyproject.toml#L52)

---

## Dependency Categories

### Core Framework Dependencies

The main dependencies are organized by purpose [/pyproject.toml#L7](/pyproject.toml#L7):

| Category | Packages | Version | Purpose |
|----------|----------|---------|---------|
| **Configuration** | `hydra-core` | ≥1.3.2 | Hierarchical config management |
| | `omegaconf` | ≥2.3.0 | Dynamic config objects |
| | `pyyaml` | ≥5.3.1 | YAML parsing |
| **Experiment Tracking** | `wandb` | ≥0.18.7 | Primary metric logging |
| | `tensorboard` | ≥2.2.1 | TensorBoard integration |
| | `neptune` | ≥1.14.0 | Alternative tracking |
| | `swanlab` | ≥0.6.3 | Alternative tracking |
| **RL Environments** | `pettingzoo` | ==1.24.3 | Multi-agent API (pinned) |
| | `supersuit` | ≥3.9.3 | Env wrappers |
| **Deep Learning** | `torch` | Latest | Neural networks |
| **CLI/Display** | `rich` | ≥13.9.4 | Terminal formatting |
| | `simple-term-menu` | ≥1.6.6 | Interactive selection |
| **Rendering** | `imageio` | ≥2.35.1 | Image/video I/O |
| | `moviepy` | ≥1.0.3 | Video editing |
| | `matplotlib` | ≥3.7.5 | Plotting |
| **Utilities** | `dacite` | ≥1.9.2 | Dataclass conversion |
| | `python-dotenv` | ≥1.0.1 | Environment variables |
| | `openpyxl` | ≥3.1.5 | Excel file generation |

Sources: [/pyproject.toml#L7](/pyproject.toml#L7)

### Workspace Package Roles

| Package | Location | Role |
|---------|----------|------|
| `harl` | `packages/HARL` | Algorithm implementations (MAPPO, HAPPO, HASAC, etc.) |
| `sumo_rl` | `packages/SUMO` | SUMO traffic simulator bindings |
| `mapdn` | `packages/MAPDN` | Power grid voltage control environment |
| `mmarl` | `packages/MMARL` | Core framework (hooks, entrypoints, config) |
| `mmarl_custom` | `packages/MMARL_custom` | Environment-specific implementations |
| `common_logger` | `packages/COMMON_LOGGER` | Shared logging utilities |
| `overcooked_ai` | `packages/overcooked_ai` | Cooperative cooking environment |

Sources: [/pyproject.toml#L52](/pyproject.toml#L52)

---

## PyPI Mirror Configuration

The project uses **CERNET mirror** for faster downloads in China [/pyproject.toml#L72](/pyproject.toml#L72):

```toml
[[tool.uv.index]]
url = "https://mirrors.cernet.edu.cn/pypi/web/simple"
default = true
```

**For users outside China**: Remove this section from `pyproject.toml` to use the default PyPI index, or configure your preferred mirror.

Sources: [/pyproject.toml#L72](/pyproject.toml#L72)

---

## Environment-Specific Components

### SUMO Installation

The SUMO traffic simulator requires system-level installation [/configure_env.sh#L9](/configure_env.sh#L9):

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

**Key points**:
- `SUMO_HOME` must point to the SUMO installation directory
- `LIBSUMO_AS_TRACI=1` enables the C++ API (faster than TraCI)
- Version ≥1.24.0 required for `libsumo` compatibility

Sources: [/configure_env.sh#L9](/configure_env.sh#L9), [/pyproject.toml#L44](/pyproject.toml#L44)

### MAPDN Data Setup

The MAPDN environment requires IEEE power grid test case data [/configure_env.sh#L22](/configure_env.sh#L22):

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

This downloads approximately **60 IEEE test cases** (case33, case141, case322, etc.) used for voltage control experiments.

Sources: [/configure_env.sh#L22](/configure_env.sh#L22)

### Graphics Dependencies

Required for environment rendering and video generation [/configure_env.sh#L31](/configure_env.sh#L31):

```bash
DEBIAN_FRONTEND=noninteractive apt install freeglut3-dev python3-opengl -y
```

**Used by**:
- `MultiWalkerEnvInterface` - BipedalWalker physics visualization
- `OvercookedInterface` - Grid world rendering  
- Video generation from episode trajectories

Sources: [/configure_env.sh#L31](/configure_env.sh#L31)

---

## Verification Steps

After running `configure_env.sh`, verify the installation:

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

Sources: [/configure_env.sh#L1](/configure_env.sh#L1), [/pyproject.toml#L6](/pyproject.toml#L6)

---

## Common Issues and Solutions

### Issue 1: Python Version Mismatch

**Symptom**: `uv sync` fails with "requires-python not satisfied"

**Solution**: Install Python 3.11 or 3.12 [/pyproject.toml#L6](/pyproject.toml#L6)

```bash
# Ubuntu/Debian
sudo apt install python3.11 python3.11-venv python3.11-dev

# macOS
brew install python@3.11
```

### Issue 2: SUMO Path Not Found

**Symptom**: ImportError when running SUMO environments

**Solution**: Ensure `$SUMO_HOME` is set [/configure_env.sh#L18](/configure_env.sh#L18)

```bash
# Check if set
echo $SUMO_HOME

# If empty, add to bashrc
echo 'export SUMO_HOME="/usr/share/sumo"' >> ~/.bashrc
echo 'export LIBSUMO_AS_TRACI=1' >> ~/.bashrc
source ~/.bashrc
```

### Issue 3: MAPDN Data Download Failure

**Symptom**: `gdown` command fails or times out [/configure_env.sh#L26](/configure_env.sh#L26)

**Solution**: Retry with explicit output path

```bash
cd packages/MAPDN/mapdn/environments/var_voltage_control/data
uv run gdown --fuzzy --output voltage_control_data.zip \
  "https://drive.google.com/file/d/1-GGPBSolVjX1HseJVblNY3KoTqfblmLh"
```

### Issue 4: OpenGL Rendering Errors

**Symptom**: "GLXBadFBConfig" or similar OpenGL errors

**Solution**: Install additional graphics libraries [/configure_env.sh#L31](/configure_env.sh#L31)

```bash
# For standard systems
sudo apt install libgl1-mesa-glx libglib2.0-0

# For headless servers
sudo apt install xvfb
export DISPLAY=:0
Xvfb :0 -screen 0 1024x768x24 > /dev/null 2>&1 &
```

Sources: [/configure_env.sh#L31](/configure_env.sh#L31)

---

## Docker-Specific Configuration

### Base Image and Pre-installed Tools

The Docker image [/.cursor/Dockerfile#L1](/.cursor/Dockerfile#L1) is based on an AutoDL PyTorch image and includes:

```dockerfile
FROM ccr.ccs.tencentyun.com/autodl-private-cloud/torch:cuda11.8-cudnn8-devel-ubuntu22.04-py310-torch2.1.2
```

**Pre-installed components**:
- Ubuntu 22.04
- CUDA 11.8 + cuDNN 8
- PyTorch 2.1.2
- MPICH development libraries [/.cursor/Dockerfile#L14](/.cursor/Dockerfile#L14)
- tmux terminal multiplexer [/.cursor/Dockerfile#L14](/.cursor/Dockerfile#L14)
- ruff and ty via uv [/.cursor/Dockerfile#L19](/.cursor/Dockerfile#L19)

Sources: [/.cursor/Dockerfile#L1](/.cursor/Dockerfile#L1)

### User Configuration

The Dockerfile creates a non-root `ubuntu` user [/.cursor/Dockerfile#L24](/.cursor/Dockerfile#L24):

```dockerfile
RUN useradd -m -s /bin/bash ubuntu && \
    echo "ubuntu ALL=(ALL) NOPASSWD:ALL" >> /etc/sudoers
USER ubuntu
WORKDIR /home/ubuntu
```

Custom configurations [/.cursor/Dockerfile#L34](/.cursor/Dockerfile#L34):
- Bash alias: `alias ur="bash run.sh"`
- tmux prefix: Changed from `Ctrl+b` to `Ctrl+a`

Sources: [/.cursor/Dockerfile#L24](/.cursor/Dockerfile#L24)

### Volume Mounting

Mount local directories for persistent storage:

```bash
docker run -it --gpus all \
  -v $(pwd):/home/ubuntu/2512-mmarl \
  -v /path/to/results:/home/ubuntu/results \
  -v /path/to/logs:/home/ubuntu/logs \
  mmarl-dev
```

Sources: [/.cursor/Dockerfile#L1](/.cursor/Dockerfile#L1), [/.cursor/environment.json#L1](/.cursor/environment.json#L1)

---

## Lock File Management

The `uv.lock` file [/uv.lock#L1](/uv.lock#L1) pins exact dependency versions for reproducibility:

```toml
version = 1
revision = 2
requires-python = ">=3.11, <3.13"
```

**Platform-specific resolution**: The lock file contains separate resolution markers for different platforms [/uv.lock#L4](/uv.lock#L4):
- Linux x86_64 and aarch64
- macOS (darwin)
- Windows

**Best practices**:
- ✅ Commit `uv.lock` to version control
- ✅ Run `uv sync` after pulling updates
- ✅ Run `uv lock --upgrade` to update all dependencies
- ❌ Don't manually edit `uv.lock`

Sources: [/uv.lock#L1](/uv.lock#L1)

---

## Quick Reference

### Essential Commands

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

### Environment Variables

| Variable | Default Value | Purpose |
|----------|--------------|---------|
| `SUMO_HOME` | `/usr/share/sumo` | SUMO installation directory |
| `LIBSUMO_AS_TRACI` | `1` | Use libsumo C++ API instead of TraCI |
| `HYDRA_FULL_ERROR` | `1` (optional) | Show full Hydra error traces |
| `DISPLAY` | `:0` (headless) | X11 display for rendering |

Sources: [/configure_env.sh#L18](/configure_env.sh#L18)

### Directory Structure

| Path | Contents | Purpose |
|------|----------|---------|
| `.venv/` | Virtual environment | Created by `uv sync` |
| `packages/` | Workspace members | Internal package development |
| `sources/` | Experiment configs | User-defined experiments |
| `results/` | Training outputs | Checkpoints, logs, videos |
| `logs/` | Evaluation logs | Metrics, CSVs, Excel reports |

---

## Next Steps

After completing the development setup:

1. **Explore Workspace Structure**: Read [Workspace and Dependencies](#9.1) for detailed package organization and dependency management with `uv`

2. **Configure Development Tools**: Read [Development Tools and Standards](#9.2) for `ruff` linting, `ty` type checking, and code style guidelines

3. **Understand Configuration**: See [Configuration System](#2.3) for Hydra-based hierarchical configuration management

4. **Run First Experiment**: See [Training Experiments](#6.1) for launching training runs with example commands

5. **Evaluate Checkpoints**: See [Checkpoint Evaluation System](#7) for systematic model testing across scenarios

Sources: [/pyproject.toml#L1](/pyproject.toml#L1), [/configure_env.sh#L1](/configure_env.sh#L1)

---

