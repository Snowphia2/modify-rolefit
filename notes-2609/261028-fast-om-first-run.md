# Fast-OM 首次检查与运行（2026-10-28）

源码：`packages/fast-om`，上游提交 `4c44605291bb7397b996579754b0284281e5ed8a`。

## 环境定位

Fast OpenModelica 是面向多 VSG 电网的三相电磁暂态仿真与多智能体控制平台。
控制量主要是惯量 M 与阻尼 D；场景包含短路、恒阻抗负荷变化、设备退出等，
支持程度取决于地图与后端。主线为 IEEE39（10 台 VSG）和 IEEE118（54 台 VSG）。
另有 33 节点、混合电源、弱网、风场实现，不能统一视为全部完成数值验收。

- `vsg_bench`：场景、指标、PPO/SAC/MAPPO、冻结评价与可追溯产物。
- `openmodelica_vsg`：模型提取、Modelica、Python 电气后端、独立物理核验。
- `envpool_openmodelica_lab`：C++ EnvPool、并行积分和构建工具。

适合研究扰动、局部频率观测与控制恢复；通信延迟和预测补偿需要另行定义并实现。
尚未接入 MMARL CustomizedEnv/HARL，当前跑通的是上游自己的接口。

## 实际执行

1. IEEE118 固定 M/D 评价：1 秒、100 次联合决策，积分步长 1 ms。
   母线59在0.2秒增加10MW恒阻抗名义负荷，0.4秒撤回。
   Python 3.12 / NumPy 2 隔离环境和现有 Python 3.11 / NumPy 1.26 环境均完成。
   最大频率偏差约0.00165051Hz，固定控制 `survived/recovered/safety_pass` 均为 true。
   这是轻量接口预检，不代表强扰动控制收益或物理等价验收。
2. MAPPO-STAB：现有环境完成64个联合决策步、3456个agent步，
   rollout=8、batch=8、hidden=16、common_causal，保存检查点；预算仅验证执行。
3. 测试：grid33、actions_backend、specs_metrics、modeling 共26项，
   上述两组依赖环境均通过。
4. 修改文件的 Ruff 自动修复检查和 ty 检查通过；ty 需增加上游包搜索路径。

产物在 `outputs-2609/261028/`：
- `fast_om_python118_probe_v3/`：Python3.12隔离环境固定评价。
- `fast_om_python118_compatible/`：现有环境固定评价。
- `fast_om_mappo_smoke64/`：64步训练和checkpoint.pt。
- `fast_om_mappo_frozen/`：该检查点冻结评价。

原项目记录了三次失败的启动检查，分别缺少 omc、遇到 NumPy 1.26 指标兼容问题，或找不到硬编码路径中的 cmake。

## 最小兼容修改

- provenance.py：缺omc时记录openmodelica=null，允许无需omc的Python后端运行。
- metrics.py：NumPy1.26回退到trapz，NumPy2继续使用trapezoid。

未修改主项目依赖配置和锁文件，未安装系统软件。
EnvPool仍缺vendor中的EnvPool、Abseil、pybind11等源码和数值库准备，
构建脚本还硬编码了原本地虚拟环境的cmake路径；当前没有跑通C++后端。
机器未检测到omc，OpenModelica独立核验未运行。

## 复现命令

在 `packages/fast-om` 下执行，下述输出目录必须尚不存在：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python -m vsg_bench.evaluate vsg_bench/configs/ieee118_load_pulse_interface_probe_v1.json --electrical-backend python --output ../../outputs-2609/fast_om_fixed_repeat
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python -m vsg_bench.train_mappo vsg_bench/configs/ieee118_load_pulse_interface_probe_v1.json --method mappo_stab --steps 64 --rollout 8 --batch 8 --hidden-dim 16 --information-mode common_causal --electrical-backend python --output ../../outputs-2609/fast_om_train_repeat
```

独立仿真/测试环境可用 `uv run --isolated --no-project --python 3.12 --with 'numpy>=2,<3' --with scipy --with pytest`。
此临时依赖集合不包含torch，不能直接用于训练。
