# Ingolstadt7 可运行性、视频与强化学习记录检查

## 结论

2026-10-22 实测：原生 SUMO 路网及车辆需求可运行；SUMO-RL 原生数值观测/动作接口可 reset 和 step；当前 HARL/CTDE 包装层因异构观测拼接失败，尚不能直接用于本场景训练。本次没有启动强化学习训练，也没有加载其他地图的 checkpoint。

## 原生 SUMO 一小时检查

- 输入：仓库现有 `packages/SUMO/sumo_rl/nets/RESCO/ingolstadt7/ingolstadt7.sumocfg` 及其 net/rou 文件，未修改原始文件。
- 时间：仿真时钟 57600–61200，即 16:00–17:00；随机种子 11。
- 控制：原路网自带的固定信号配时，无额外道路/需求扰动。
- 显式设置 `--time-to-teleport -1`，不靠拥堵 teleport 消除车辆。
- 退出码 0，最后逐秒日志时刻 61199 秒；墙钟运行约 2.52 秒。
- 完成 2819 辆行程；已进入但未完成 163 辆，入口待插入 48 辆。完成行程平均时长约 131.47 秒、平均 timeLoss 约 87.46 秒，后两项只统计完成车辆，不代表全部计划车辆的最终延误。
- SUMO 汇总记录碰撞 0、teleport 0。

原始路网出现 `gneJ210` 的 unsafe green 警告：同一车道被多个大写 G 链接指向，警告涉及两个车道。此次保留原始配时并记录警告，没有悄悄改成小写 g。一次运行无碰撞不等于原相位已完成安全核验，正式控制实验前应核查该相位定义。

原始日志和逐车结果：`outputs-2609/261022/ingolstadt7_smoke/` 内的 `native_stdout.log`、`native_stderr.log`、`summary.xml`、`tripinfo.xml`、`report.json`。

## 视频

- 文件：`outputs-2609/261022/ingolstadt7_smoke/ingolstadt7_fixed_time.mp4`。
- 内容：先预热 5 分钟，再录制仿真时钟约 16:05–16:20 的 15 分钟交通；每两秒取一帧，10 fps，20 倍播放，最终 45 秒。
- 画面：左侧走廊全景，右侧两个复杂路口近景；显示原始固定配时、时钟、在网车辆数。车辆颜色来自 SUMO 渲染，不表示我们添加了事故。
- 编码：H.264、1600×960、450 帧、约 3.1 MiB。完整扫描帧数并解码首尾帧成功；首尾平均像素差约 11.70，另人工检查了 `preview.png` 中的道路和车辆。
- 七个信号控制器在录制中均记录到相位状态变化。
- 视频是 SUMO 仿真画面，不是生成式视频，也不是强化学习策略效果展示。

录制时遇到 GUI 新视窗异步创建的问题，已加入等待视窗就绪。复用已成功的原生检查后重试视频，未重复进行一小时检查。

## 强化学习接口检查

直接使用 `sumo_rl.SumoEnvironment`，设置 begin_time=57600、num_seconds=60、delta_time=5、seed=11，成功 reset，并执行 12 个控制步，结束于 57660 秒。该短检查使用各路口动作 0，仅验证接口，不能作为控制基线成绩。

| 信号控制器 | 默认观测长度 | 可用绿灯动作数 |
|---|---:|---:|
| 32564122 | 17 | 2 |
| cluster_1757124350_1757124352 | 16 | 3 |
| cluster_306484187…306484190 | 28 | 3 |
| gneJ143 | 22 | 3 |
| gneJ207 | 18 | 3 |
| gneJ210 | 24 | 3 |
| gneJ260 | 20 | 3 |

原样构造 HARL 的 `PettingZooSumoEnv` 时，在 reset 的 `SumoEnvironmentPZWithGlobalState.state()` 中执行 `np.array(obs).flatten()`，因观测长度不等而抛出 ValueError。对应错误与调用栈保存在 `harl_interface_check.json`。

此外，集中状态空间当前按第一个路口观测长度乘路口数构建，声明为 119 维，而本地图原始观测拼接应为 145 维。仅修复数组拼接仍不够，还需核对全局状态声明、runner 的观测打包、参数共享条件及动作 mask。适配应限定在新场景实验层，避免影响现有网格实验。

## 训练记录

本地检查了 `mmarl_models/`、`sources/new_arch/results/`、`sources/new_arch/runs/` 的配置，并搜索 `outputs/` 中的相关文本记录。找到 67 份含 `env_args.net_file` 的 config.json，分布为：2×2 两份、3×3 四十四份、4×4 二十一份，未找到 Ingolstadt 配置。文件名和相关脚本/笔记搜索也未找到既有 Ingolstadt7 训练产物。本结论限于当前本地目录，不包括远程 W&B 项目或外部存储。检查证据为 `training_record_search.json`。

公开研究方面，[RESCO 原论文](https://people.engr.tamu.edu/guni/papers/NeurIPS-signals.pdf)包含 Ingolstadt Corridor 的 IDQN、IPPO、MPLight、FMA2C 等训练比较，Figure 4 提供训练曲线，Table 1 提供五个随机种子平均的最佳 episode 成绩；最佳 episode 成绩不能当成最终稳定性能。这些公开结果并不代表仓库已有可直接加载的对应权重，也不能直接和本次固定配时的 SUMO timeLoss 数字排名。

## 复现

脚本：`script-2609/ingolstadt7_smoke_video.py`。依赖本机现有的 sumo、sumo-gui、Xvfb 与 uv 环境；视频编码使用 imageio-ffmpeg 自带的 FFmpeg。

```bash
uv run python script-2609/ingolstadt7_smoke_video.py \
  --output outputs-2609/261022/ingolstadt7_smoke/NEW_RUN
```

输出目录默认拒绝覆盖；只重试录制时可添加 `--resume-video`，但要求目录已有同种子、同路网及需求哈希的成功原生检查。脚本已通过 Ruff 和 ty。接下来适合先完成异构接口适配，再训练新的 CTDE 控制基线。
