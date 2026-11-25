# Install python dependencies
# this may take a while (~a few minutes)
# please edit pyproject.toml/[[tool.uv.index]] to use a index which is faster in your region; if you are not in China, you can remove the index line to use pypi.org
uv sync

# pettingzoo warns when action is out of bound. it is annoying.
sed -i '60,62 s/^/        # /' .venv/lib/python3.11/site-packages/pettingzoo/utils/env_logger.py

# Install SUMO
# 设置非交互模式，避免需要手动确认
export DEBIAN_FRONTEND=noninteractive

apt update
apt install software-properties-common -y
add-apt-repository ppa:sumo/stable -y
apt-get update
apt-get install sumo sumo-tools sumo-doc -y
echo 'export SUMO_HOME="/usr/share/sumo"' >> ~/.bashrc
echo 'export LIBSUMO_AS_TRACI=1"' >> ~/.bashrc
source ~/.bashrc

# Install MAPDN
mkdir packages/MAPDN/mapdn/environments/var_voltage_control/data
cd packages/MAPDN/mapdn/environments/var_voltage_control/data
uv pip install gdown
uv run gdown https://drive.google.com/file/d/1-GGPBSolVjX1HseJVblNY3KoTqfblmLh/view?usp=sharing --fuzzy
unzip voltage_control_data.zip
rm voltage_control_data.zip
mv voltage_control_data/* .

# 安装图形相关依赖（非交互模式）
DEBIAN_FRONTEND=noninteractive apt install freeglut3-dev python3-opengl -y