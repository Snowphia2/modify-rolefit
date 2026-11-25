# MATPOWER源数据

　　此目录保存官方MATPOWER仓库在manifest.json记录的commit下的case33bw、case9、case39及LICENSE。原文件保持原字节和版权说明，读取时验证SHA256。来源为[MATPOWER官方仓库](https://github.com/MATPOWER/matpower/tree/2e0ef79a6c4526858ee923491d92781ad4507fb7/data)。这些文件为潮流数据，尚未构成新建VSG动态地图。

| case | 母线 | 原始源 | 原始支路 | 初始闭合支路 | 负荷MW/Mvar |
|---|---:|---:|---:|---:|---:|
| case33bw | 33 | 1 | 37 | 32 | 3.715 / 2.3 |
| case9 | 9 | 3 | 9 | 9 | 315 / 115 |
| case39 | 39 | 10 | 46 | 46 | 6254.23 / 1387.1 |

　　case33bw原文件的数值表使用kW/kVAr和Ω，表后MATLAB语句完成单位换算。cases.py执行同一换算：负荷除以1000，支路R/X除以12.66²/10 Ω。其5条原始开路联络支路保持开路状态；新增12–31联络线需要独立参数，不能以原表已有支路冒替。

　　case39是官方MATPOWER39母线潮流案例，不替代已有GRID39-A10源模型。新增混合地图需要登记设备扩展、初态、SG/风场模型及单位转换，并重新通过原生动态gate。
