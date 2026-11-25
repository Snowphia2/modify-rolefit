# Ingolstadt21 控制器ID、agent顺序与地图编号

ID直接读取net.xml的tlLogic，强化学习没有重新分配它们。框架按SUMO getIDList返回顺序建立agent列表；本轮实际顺序与字符串字典序一致，已与保存轨迹的agents逐项核对。
注意字符串顺序不是数字大小顺序：243351999会排在2330725114后。actor_agent0.pt对应第一行，而不是名为0的路口。

J01–J21是本次为了阅读添加的别名，等于此前拓扑图1–21；没有修改网络ID、checkpoint或one-hot编码。

![路网位置、控制器ID与训练agent对应](assets/topologies/ingolstadt21_named_map.png)

[SVG矢量总图](assets/topologies/ingolstadt21_named_map.svg)。红色J16即gneJ143/agent15。

![J16积压来源局部图](assets/topologies/ingolstadt21_j16_bottleneck.png)

蓝色为43.58米来源路段，红色为0.92米直接受控入口，虚线为对应相位2服务的内部movement路径。
红点表示控制节点几何中心，非每条车道的停车线位置。

## 命名来源及边界

- 纯数字：沿用网络输入中的原始数字型标识，不能当作训练序号、坐标或优先级。没有原始导入/改名历史，不能逐个保证它们仍对应某个现存OSM对象。
- gneJ数字：符合NETEDIT编辑生成junction标识的常见形式；这里被保留为信号控制器名字。后缀不是21路口中的排名。网络头部记录2021-05-27由NETEDIT1.9.1生成。
- cluster_...：保留聚合/合并标识的命名痕迹。不能只数名字中的数字来推断当前几何节点数；应查实际connection和junction映射。
- 信号控制器TLS ID和几何junction ID是两种标识；例如gneJ143对应的几何节点是一个cluster_...，两者不必相同。21指21个控制器，不是所有道路交叉几何点的总数。
- 本网络没有保留可直接用于这些入口的道路name属性，不能将数字ID直接解释为街道名。

## 完整对应表

| 别名/图号 | agent索引 | SUMO控制器ID | 合法动作数 |
|---|---:|---|---:|
| J01 / 1 | 0 | `1863241632` | 3 |
| J02 / 2 | 1 | `2330725114` | 3 |
| J03 / 3 | 2 | `243351999` | 3 |
| J04 / 4 | 3 | `243641585` | 3 |
| J05 / 5 | 4 | `243749571` | 4 |
| J06 / 6 | 5 | `30503246` | 3 |
| J07 / 7 | 6 | `30624898` | 3 |
| J08 / 8 | 7 | `32564122` | 2 |
| J09 / 9 | 8 | `89127267` | 3 |
| J10 / 10 | 9 | `89173763` | 4 |
| J11 / 11 | 10 | `89173808` | 3 |
| J12 / 12 | 11 | `cluster_1427494838_273472399` | 4 |
| J13 / 13 | 12 | `cluster_1757124350_1757124352` | 3 |
| J14 / 14 | 13 | `cluster_1863241547_1863241548_1976170214` | 4 |
| J15 / 15 | 14 | `cluster_306484187_cluster_1200363791_1200363826_1200363834_1200363898_1200363927_1200363938_1200363947_1200364074_1200364103_1507566554_1507566556_255882157_306484190` | 3 |
| J16 / 16 | 15 | `gneJ143` | 3 |
| J17 / 17 | 16 | `gneJ207` | 3 |
| J18 / 18 | 17 | `gneJ208` | 3 |
| J19 / 19 | 18 | `gneJ210` | 3 |
| J20 / 20 | 19 | `gneJ255` | 3 |
| J21 / 21 | 20 | `gneJ257` | 3 |

合法动作从0开始编号，按SUMO-RL过滤原始程序得到的绿灯相位顺序排列；不同路口的动作0不表示同一个地理方向。
每个动作放行的movement要根据对应相位state字符串及connection.linkIndex查询；不能统一解释为南北/东西。

完整几何节点、坐标和入口车道数见 [CSV](assets/topologies/ingolstadt21_controller_ids.csv) / [JSON](assets/topologies/ingolstadt21_controller_ids.json)。
原图见 [Ingolstadt21拓扑](assets/topologies/sumo_ingolstadt21.png)。

参考：[SUMO信号控制器可控制多个路口](https://eclipse.dev/sumo/docs/Simulation/Traffic_Lights.html)、[NETEDIT属性说明](https://sumo.dlr.de/docs/Netedit/attribute_help.html)。
