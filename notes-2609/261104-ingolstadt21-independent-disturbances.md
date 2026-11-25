# Ingolstadt21 独立扰动接口

## 实现与复用情况

现有框架有瞬时/持续车流注入和车道关闭事件。但旧关闭事件没有恢复窗口，会重路由并可能移除等待车辆；旧注入事件按控制步设置流量，并依赖全局随机路由选择。之前4×4实验的限速操作也没有成为当前21路网可独立配置的事件。

本次在实验层新增三个可复用事件，保留旧事件行为，使用现有Event/Playbook注册表及环境工厂Hook链。未改IPPO观测、奖励或模型权重。

| 事件配置 | 意义 | 强度 | 到期行为 |
| --- | --- | --- | --- |
| `DirectionalSurgeParams` | 一个来源方向按完整路径增加需求 | `extra_vehicles_per_s`，额外辆/秒 | 停止新增，保留已计划、待入网和在网车辆 |
| `RoadSlowdownParams` | 指定edge所有车道临时限速 | `speed_factor`，相对各车道原限速 | 恢复每条车道各自原限速 |
| `TemporaryLaneClosureParams` | 指定一条车道禁止车辆准入 | `lane_id` | 恢复原有效车辆类别权限 |

所有配置都有唯一`name`、`start_s`、`end_s`。窗口是**相对回合开始的仿真秒**，采用`[start_s, end_s)`，不是绝对SUMO时间或训练global_step。时间须对齐`delta_time`且位于回合内。

限速是通行能力下降的代理，不能直接声称限速减半就等于容量减半。车道关闭是权限关闭，不是插入一辆静止故障车；原已在车道中的车辆仍可能驶出。没有自动删除车辆、额外强制全网绕路或关闭相邻车道。单车道关闭要求该路段至少还有一条允许小汽车的车道。

## 21路网现成配置

场景层：`packages/MMARL_custom/mmarl_custom/customized_envs/sumo_ingolstadt21/disturbances.py`。

| `preset`名称 | 默认位置 | 默认参数 |
| --- | --- | --- |
| `surge` | 来源`124812856#0`，目的地`-128361102#1` | 900–1500秒，额外0.1辆/秒，共60辆 |
| `slowdown` | 道路`201089423#0` | 900–1500秒，限速为原来的50% |
| `closure` | 车道`128361109#1_1` | 900–1500秒，只关闭该车道 |
| `multi` | 上述三个位置 | 三类扰动同时启用 |

车流使用静态路网的小汽车最短路径，构造场景时确定完整路线；运行中不根据不同策略的拥堵情况重新选择需求路线。额外车辆从窗口左端开始等间隔安排，右端不安排；日志的`planned_vehicles`是提交的出发计划数量，不等于成功入网数量。

以上道路已检查存在且可通行，限速与关闭道路均有多条小汽车车道。这些是可运行示例，尚未按拥堵效果筛选，也不是专门针对J16选择的最优扰动位置。

### 单项启用

```python
from mmarl_custom.customized_envs.sumo_ingolstadt21.exp_config import Ingolstadt21DTDEEnvConfig
from mmarl_custom.customized_envs.sumo_ingolstadt21.disturbances import preset
from mmarl.framework.core.configs.env_id import SumoInterfaceFactory

cfg = Ingolstadt21DTDEEnvConfig(
    playbook_specs=[preset('closure', start_s=900, end_s=1500)],
)
env = SumoInterfaceFactory().create_env(cfg)
# 后续正常seed/reset/step；结束后env.close()。
```

在训练或评估RunConfig中，分别设置`env_cfg.playbook_specs`或`eval_env_cfg.playbook_specs`。原配置默认不启用扰动。通过公开工厂构造环境，不能直接实例化不带插件的底层接口并期待事件生效。

### 多位置、错时、同类型多个事件

```python
from mmarl_custom.envs.sumo.disturbances import (
    DisturbanceParams, RoadSlowdownParams, TemporaryLaneClosureParams,
    disturbance_spec,
)

cfg.playbook_specs = [disturbance_spec(DisturbanceParams(
    slowdowns=[
        RoadSlowdownParams(name='slow_A', edge_id='201089423#0',
                           start_s=900, end_s=1500, speed_factor=0.5),
        RoadSlowdownParams(name='slow_B', edge_id='124812856#0',
                           start_s=1200, end_s=1800, speed_factor=0.3),
    ],
    closures=[
        TemporaryLaneClosureParams(name='fault_C', lane_id='128361109#1_1',
                                   start_s=1100, end_s=1600),
    ],
))]
```

一个环境用一个`DisturbanceParams`容器组合所有这些事件。三类列表默认均为空，可只填写任一类。事件不调用彼此、不修改预测器或控制器；同一资源的同类事件窗口不得重叠，避免恢复顺序相互覆盖。可以在同一道路同时限速与关闭一条车道，两者分别保存并恢复速度与权限。

## 冻结评估入口

只运行已有IPPO，不调用预测服务：

```bash
uv run python script-2609/run_ingolstadt21_disturbances.py \
  --scenarios normal surge slowdown closure \
  --modes ippo --seeds 9001 9002 9003 \
  --seconds 3600 --start 900 --end 1500 \
  --output outputs-2609/261104/ingolstadt21_independent_disturbances
```

多位置组合：改成`--scenarios multi`。同时评价原配时：`--modes fixed ippo`。接原有补偿：`--modes ippo persistence fim-ode odeformer`，模型组需要已启动的本地推理服务，支持`--api-url`。

目前预测补偿仍只修改J16；这个入口只是把独立扰动接到原补偿接口，**没有自动扩展为多路口补偿控制器**。

入口复用原冻结评价器，保存场景配置、源码快照、CSV/NPZ、SUMO输出、检查点哈希和汇总结果，拒绝覆盖已有输出目录。每个事件的开始、结束、原速度/权限及计划车数写入`python.log`的`[SUMO disturbance]`记录。

动态注入车辆不在原trip文件中。本次同步修复上游传感器的pending归属：对已到时的动态车辆读取其自身路线起点，防止KeyError或漏计；不读取未来出发计划。

## 验证

执行：

```bash
uv run --with pytest python -m pytest -q \
  script-2609/test_sumo_disturbances.py script-2609/test_traffic_compensation.py
```

覆盖确定性需求计划、窗口边界、各车道速度恢复、车辆权限恢复、不删车、配置错误与重叠拒绝、动态pending归属，以及四类预设在真实21路网的触发/恢复、重复reset、OmegaConf序列化和21×68观测兼容性。

本次共20项测试通过，修改文件的Ruff自动修复检查及ty检查通过。

另外使用已有冻结IPPO完成normal/surge/slowdown/closure/multi各60秒的命令行检查，扰动10秒开始、30秒恢复；产物位于`outputs-2609/261104/ingolstadt21_disturbance_validation/`。组合扰动与旧值补偿的60秒入口检查也通过，保存于`outputs-2609/261104/ingolstadt21_disturbance_compensation_validation/`。这些短回合仅验证接口，不代表正式扰动效果或预测收益。原路网已有的unsafe-green警告仍存在。
