# Fast-OM 有功—相角响应与角色拓扑图记录

这批图都从仿真轨迹出发。基本记录单位是 **一台机组 × 一个时间窗口**。散点图展示窗口特征，拓扑图则取某个窗口结束时刻，把每台机组的标签画回它的接入位置。下面几版采用了不同的基准、相角统计量和判档规则，图例颜色的含义也不同。

## 1. IEEE39 原始百分比散点与 P/C/L 分档

![原始角色散点](../sources/new_arch/results/261126/fast_om_ieee39_role_score/reference_style.png)

- **数据**来自 GRID39-A10 的固定 M/D 工况 `fault16_power35_delayed`。16 号母线在 10.00 s 三相短路，10.05 s 发出切除指令；35 号接入源的有功指令在 10.30–12.30 s 下调 80 MW。使用 10 台 VSG 的时间戳、电气有功、机组相角和频率。
- **如何形成点**。用 9–10 s 的机组平均出力作为各自基线。横轴是 200 ms 窗口内平均有功差值除以本机基线，再乘 100。相角先去掉每一时刻在线机组的平均相角，再扣除本机扰动前的相对相角基线。纵轴取窗口内绝对值最大的相角偏移，并保留原符号。窗口每 100 ms 滑动一次，共 99 窗 × 10 台。灰线按时间连接同一台机组，图中 U 编号标出各机组分数绝对值最大的点。
- **如何分档**。原版把瞬时归一有功偏差乘以系统频率需求信号（60 Hz 减机组均频），取窗口平均，再与有符号相角项按 0.6 / 0.4 加权。两项分别按尺度标准化，分数以零为中心，经 tanh 压缩。旧规则将离线、裕度低于 0.10 或分数低于 −0.25 判为 L；分数至少 0.25 且裕度至少 0.30 判为 P，其余为 C。该轨迹缺少可验证裕度，旧版代入了 0.5，所以颜色主要反映这个分数的阈值。图中绿 P 70 点、黄 C 871 点、紫 L 49 点。
- **右侧条形**只用至少一台机组标签不是 C 的窗口（58%）。时间纯度 0.80 是各窗口内最常见标签比例的平均；机组纯度 0.86 是各机组跨窗口最常见标签比例的平均。两值描述标签集中程度。

[原始轨迹](../sources/new_arch/results/261120/fast_om_ieee39_mappo/role_scene_batch_v2/fault16_power35_delayed/fixed/) · [分档脚本](../sources/new_arch/runs/261126/role_score/contribution_score.py)

## 2. 跨工况对照与 MW 修订

![六组扰动比较](../sources/new_arch/results/261127/role_score_disturbance_sweep/disturbance_branches.png)

跨工况扫描沿用上图的百分比横轴和有符号相角纵轴，颜色改为机组编号。扫描已有 60 组扰动，截取短路投入后 1 s、源出力变化后最多 2 s、事件结束后 1 s，留下 12,410 个机组窗口点。图只展示原工况和另外五组明显案例，灰色加号为各工况扰动前的参照窗口。U1 的斜线在多组图中复现，同一条机组轨迹可以跨过旧版的多个分档。U1 基准约 −26 MW，这个负且较小的分母使百分比轨迹翻向并放大。

![有符号 MW 对照](../sources/new_arch/results/261127/role_score_mw/fault16_power35_delayed/trajectories_mw.png)

MW 修订版仍用同一批机组窗口及相角定义。横轴直接画窗口平均有功减去扰动前基线，单位 MW。左右分别显示全范围和局部放大，颜色对应 U1–U10。连续分数的有功项另用端口视在功率峰值归一。原始轨迹没有该通道，通过同配置回放获取端口电压，核对时间、有功和电流与原始轨迹一致后，用端口电压及电流估计视在功率。该峰值是容量代理，裕度仍记为 `h=NaN`、`h_known=False`，角色留空。

![三个阶段的时间箭头](../sources/new_arch/results/261127/role_score_mw/fault16_power35_delayed/time_sections_mw.png)

箭头图进一步只保留三个阶段的短截面。点形标识窗口结束时刻，箭头连接同一机组从早到晚的窗口点。故障投入面板用 9.90、10.05、10.20 s；降出力面板用 10.30、10.50、11.00、12.10 s；恢复面板用 12.30、12.50、12.90、13.30 s。到 12.10 s，U7 约 −71 MW，U1 和 U3 分别约 +34 和 +27 MW。到 13.30 s，三者分别约 −3、+2 和 0 MW。由此可追踪谁增发、谁回撤，以及回撤速度。

[跨工况斜率](../sources/new_arch/results/261127/role_score_disturbance_sweep/slopes.csv) · [MW 窗口与分数](../sources/new_arch/results/261127/role_score_mw/fault16_power35_delayed/scores.csv) · [箭头截面数据](../sources/new_arch/results/261127/role_score_mw/fault16_power35_delayed/time_sections_mw.csv)

## 3. 暂态拓扑如何上色

![16+35 的六张拓扑](../sources/new_arch/results/261120/fast_om_ieee39_mappo/role_power_angle_v1/fault16_power35_delayed_topology.png)

这张图来自早期 `role_power_angle_v1` 的三簇结果。仍用 16+35 的固定 M/D 轨迹，但先在同一时刻与匹配的无扰动轨迹作差。每台 VSG 的聚类输入是窗口平均有功差值除以机组功率设定值，以及去除机群公共分量后的相角峰峰值。前一项带正负，后一项是非负的振荡幅度。该实验用变换、标准化后的二维特征拟合 K-means，并按与三个簇中心的距离赋 P0/P1/P2。

图取 9.9、10.1、10.5、10.9、12.4、13.5 s 六个窗口终点。对每一帧，用「工况 + 窗口终点 + VSG 编号」查窗口标签，再用 VSG 的接入母线定位。U1 对应单独画出的 T→39 接入点；U7 落在母线 35。普通网络节点是灰色，方框标记扰动位置。淡绿、黄、紫分别为 P0、P1、P2。比如 10.9 s 的 P0 是 T→39、31、35，P1 是 21、34、37、38，P2 是 32、24、30。标签描述二维特征分组，支撑或拖累全网仍需另用物理指标验证。

[历史窗口标签与母线对照](../sources/new_arch/results/261120/fast_om_ieee39_mappo/role_power_angle_v1/window_groups.csv)

## 4. 长时序风电拓扑如何上色

![风电六张拓扑](../sources/new_arch/results/261125/fast_om_wind39_long/refined/topology_minutes/wind_mild_topology_30s.png)

这张图来自 GRID39-Y8 的 `wind_mild`。30 号风机在 120–360 s 爬坡减出力 25 MW，32、35 号风机分别在 600、1020 s 掉出力 45、70 MW。输入轨迹有电气有功、相角、在线状态和风机出力。上色对象是 38、39 号同步机和八台储能 VSG，方框标记对应的风电事件位置。

每个样本使用 30 s 后向窗口，底层窗口每 5 s 更新。聚类特征是窗口平均有功相对初始平衡端口出力的偏差比例，以及去初相角和在线机组公共分量后的相角峰峰值。该图用 `wind_east`、`wind_west`、`wind_severe` 的事件附近且储能未退出的窗口拟合三个中心，再把 `wind_mild` 的窗口分到最近中心。六帧只抽取 490、610、730、850、970、1030 s，图题为分:秒和每簇的机组数。10:10 这一帧为 2/4/4，17:10 为 0/4/6。每一帧按窗口终点查标签，再按 `source_buses` 将颜色放回接入母线。

[风电轨迹与扰动配置](../sources/new_arch/results/261125/fast_om_wind39_long/refined/wind_mild/) · [快照按组列出的母线](../sources/new_arch/results/261125/fast_om_wind39_long/refined/topology_minutes/snapshot_groups.csv) · [分组与绘图脚本](../sources/new_arch/runs/261125/fast_om_wind39_long/topology_only.py)

两张现有拓扑图使用各自的 K-means 标签；原散点使用 P/C/L 分数阈值；MW 散点及箭头图以机组着色。以后要把同一套新标签画回拓扑，需要同一工况、同一窗口终点、同一机组到母线的映射，并直接使用该版标签表。
