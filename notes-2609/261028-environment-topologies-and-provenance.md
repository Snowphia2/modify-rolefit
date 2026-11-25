# 电网与 SUMO 拓扑、模型规模和数据来源

日期：2026-10-28。图片存放在本文件旁的 `assets/topologies/`，同时提供 PNG 和 SVG。

## Fast-OM：IEEE118

![IEEE118 VSG 拓扑](assets/topologies/ieee118_vsg_topology.png)

118 个母线、54 台可控 VSG、186 条运行支路。橙色为 VSG 接入母线，
灰色为其他母线，红圈59为首次运行场景的负荷扰动位置。布局由弹簧算法生成，
仅表示连接关系，没有地理距离意义；平行支路在图中重叠。
电气连接也不等于智能体通信连接。VSG 接入母线可以同时承载负荷。

数据源：`packages/fast-om/openmodelica_vsg/ieee118/data/case118.m`；
读取函数为同目录上一级 `network.py` 中的 `load_case()`。
节点映射： [ieee118_vsg_nodes.json](assets/topologies/ieee118_vsg_nodes.json)。

## Fast-OM 其他规模

下表来自注册地图、地图说明与实现代码；已注册不代表本机已运行或所有工况均通过物理验收。

| 地图 | 母线数 | 可控 VSG / 智能体数 | 补充说明 |
|---|---:|---:|---|
| GRID118-A54 | 118 | 54 | 本机 Python 仿真、短训练、冻结评价已运行 |
| GRID39-A10 | 39 | 10 | 原始 SLX 追踪的全 VSG 模型，独立于 MATPOWER 混合39 |
| GRID33-K2 | 33 | 2 | 另有固定频率外源；在18、33母线增加VSG |
| GRID33-K2-TIE | 33 | 2 | 带额外联络线的版本 |
| GRID9-G4 | 9 | 4 | 原3台SG，另增4台VSG |
| GRID39-K5 | 39 | 5 | 原10台SG，另增5台VSG |
| GRID39-Y8 | 39 | 8 | 2台SG、8台储能VSG、8台跟网型风电源；完整长时资格有边界 |
| WEAKGRID-Y2 | 3 | 2 | 人工声明的星形弱网，另有固定频率外源 |
| WEAKGRID-Y4 | 5 | 4 | 同上 |
| WEAKGRID-Y8 | 9 | 8 | 同上 |

## 模型是如何建立的

应分开看三层：

1. **基础拓扑与潮流参数**：IEEE118文件标明来自华盛顿大学IEEE测试案例档案，
   含母线需求、机组数据、支路参数等；33/9/混合39使用固定版本MATPOWER案例，
   原始文件与SHA256有登记。不是随意连线后凭空设置所有参数。
2. **VSG与动态模型**：在上述基础上由研究者实现和适配。
   IEEE118将54个源位置建模为VSG，采用声明的M/D、恒阻抗负荷和三相扩展等假设。
   混合地图的新增VSG位置、容量、SG简化模型，以及弱网星形结构，也有人工补充设定。
3. **运行轨迹**：频率、功率、电压等由仿真求解产生，当前不是实际电网传感器采集数据。
   不能据标准案例来源声称54台实际VSG的参数与现场故障轨迹均已验证。

原GRID39-A10来自仓库中的Simulink/SLX模型迁移，不能直接套用新增MATPOWER39混合地图的来源说明。
项目文档还明确保留MATLAB数值参考不足、参数修复前历史结果失效等边界。

外部来源：
- [MATPOWER case39官方说明](https://matpower.org/docs/ref/matpower5.0/case39.html)：标准39节点案例代表新英格兰系统特征，非真实系统某一时刻的完整精确模型。
- 本地来源说明：`packages/fast-om/vsg_bench/data/matpower/README.md`、`manifest.json`、
  `vsg_bench/maps/*.md`、`vsg_bench/wind39.py`、`openmodelica_vsg/ieee118/network.py`。

## SUMO 四套路网

用户已明确的前三套为Grid4×4、Ingolstadt7、Ingolstadt21。
第四套已由用户确认为Cologne8。

![SUMO四套路网](assets/topologies/sumo_four_networks.png)

| 路网 | 独立信号控制器 | 非内部有向道路edge数 | 单图 |
|---|---:|---:|---|
| Grid4×4 | 16 | 80 | [PNG](assets/topologies/sumo_grid4x4.png) |
| Ingolstadt7 | 7 | 95 | [PNG](assets/topologies/sumo_ingolstadt7.png) |
| Ingolstadt21 | 21 | 853 | [PNG](assets/topologies/sumo_ingolstadt21.png) |
| Cologne8 | 8 | 149 | [PNG](assets/topologies/sumo_cologne8.png) |

从 `packages/SUMO/sumo_rl/nets/RESCO/<场景>/<场景>.net.xml` 读取道路的首条车道折线和路口坐标。
没有运行SUMO，也没有重新合成路网。每个子图保持自身坐标比例，但四个面板的比例尺不同。
道路为灰线，信号控制路口为橙点；未绘制行驶方向箭头、内部转向连接和全部车道。
信号控制器数量按唯一tlLogic ID统计，与道路几何节点总数不同。
一个控制器可能控制多个几何路口；图上的数字为排序后的展示序号，不是原始信号ID或既定训练agent顺序。
控制器ID、几何节点、坐标与网络文件哈希见
[sumo_network_manifest.json](assets/topologies/sumo_network_manifest.json)。

这些图展示的是道路几何，不是控制器之间的一跳通信图；中间存在无信号节点时，
仍须按有向车流路径和转向连接另行定义控制器邻接关系。

复现：在主仓库根目录执行 `uv run --no-project python script-2609/plot_sumo_topologies.py`。
该脚本Ruff与ty检查通过，四套网络解析后的控制器数与16/7/21/8命名规模一致。
