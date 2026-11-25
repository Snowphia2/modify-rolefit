# Ingolstadt21 视频与 MAPPO/IPPO 训练接入

## 已生成视频

[播放/下载MP4](../outputs-2609/261028/ingolstadt21_video_seed11/ingolstadt21_fixed_time.mp4)

![视频预览](../outputs-2609/261028/ingolstadt21_video_seed11/preview.png)

原始信号配时、seed11、拥堵teleport关闭；先预热30分钟，再录制约16:30–16:45，
每2秒一帧、10fps、20倍速，最终45秒、450帧、1600×960、H.264。
左侧为全景，右侧为243641585与gneJ207近景。
已扫描帧数、解码首尾帧并检查预览；不是RL策略视频。
录制源码、输入哈希、相位状态计数和解码信息保存在视频目录。

重新录制时须选未存在的输出目录：

```bash
uv run python script-2609/ingolstadt21_video.py --output outputs-2609/ingolstadt21_video_repeat
```

## 正式训练指令

从主仓库根目录执行。沿用Ingolstadt7首轮的100800累计环境步、4并行环境、
10秒决策、360步/回合、64×64网络、seed11、每5次更新评估1回合。
每套70次更新、280个训练回合、14次训练期间评估，预算不乘智能体数。
CPU命令与此前IPPO运行方式一致，避免SUMO仿真阶段GPU利用率不足造成误解。

MAPPO：

```bash
cd /root/2605-work2
uv run python script-2609/ingolstadt21_mappo/config.py \
  train_algo_cfg.train.num_env_steps=100800 \
  train_algo_cfg.device.cuda=false \
  'hydra.run.dir=outputs-2609/${now:%y%m%d}/ingolstadt21_mappo/hydra/${now:%H%M%S}'
```

独立IPPO：

```bash
cd /root/2605-work2
uv run python script-2609/ingolstadt21_ippo_dtde/config.py \
  train_algo_cfg.train.num_env_steps=100800 \
  train_algo_cfg.device.cuda=false \
  'hydra.run.dir=outputs-2609/${now:%y%m%d}/ingolstadt21_ippo_dtde/hydra/${now:%H%M%S}'
```

可分两个终端执行；顺序运行更便于观察性能且避免争抢CPU。
扩大预算可改为1008000步（700次更新），首轮100800步主要用于对齐7节点已有试验，
不保证21节点在相同环境步数下收敛。不要加载7节点权重，观测/critic尺寸不同。

## 方法和数据边界

| 项目 | MAPPO/CTDE | IPPO/DTDE |
|---|---|---|
| actor输入 | 每路口本地68维 | 每路口本地68维 |
| actor参数 | 21路口共享 | 21套独立actor及优化器 |
| critic输入 | 全网拼接1428维 | 各自本地68维 |
| critic参数 | 一个集中critic | 21套独立critic及优化器 |
| 奖励 | 全网受控入口平均排队的负值 | 各路口入口排队的负值 |
| 动作 | 4个统一槽位，掩码限制为各路口实际2–4相位 | 相同 |
| ValueNorm/优势 | 复用MAPPO共享流程 | 各路口独立统计 |

68维来自：4相位槽+1最小绿灯标记+14密度槽+14排队槽+14车道mask+21路口ID。
ID与lane-mask是静态结构，不含远端动态真值；IPPO未实现多机器部署。
IPPO复用HARL PPO实现，底层算法注册名仍可能显示mappo，实际runner为独立学习器。
奖励、参数共享和critic信息同时变化，不能把成绩差异单独归因于CTDE/DTDE。
训练/评价信号由SUMO-RL根据绿灯动作重新构造，不能视为原配时相位逐项原样执行。

原始配时的gneJ210 unsafe green警告仍保留在原网络中；新配置开启SUMO警告输出，
没有静默改网。短回合验证期间构造原网络时仍能观察到警告。
当前接入验证没有替代完整冲突相位安全核验，后续比较须注明原网络版本。

## 保存内容

- MAPPO：`outputs-2609/日期/ingolstadt21_mappo/`。
- IPPO：`outputs-2609/日期/ingolstadt21_ippo_dtde/`。
- 每次run下保存配置、定制环境快照、日志和`train/result/models/`。
- 评估改善时保存最佳权重，正常结束保存`models/latest/`。
- 训练轨迹在各自`trajectories/run_时分秒/`，包含agent顺序、观测、动作、队列与物理时间。
- 复用的接口/runner位于`sumo_ingolstadt/`，自动定制环境快照仅覆盖新21配置目录，
  复现实验还需要保留父目录共享实现及框架代码版本，不能认为两文件快照已自包含全部依赖。
- 沿用7节点的保存语义，权重和ValueNorm可保存，但不保证Adam等优化器状态完整续训。

## 本次验证

1. 两种环境各完成40秒/4决策步：21×68观测、MAPPO21×1428或IPPO21×68状态、
   动作mask、非法动作拒绝、奖励口径、终止时间与轨迹保存通过。
2. 两种学习器各完成一次真实4步采样、回报计算和梯度更新；损失/参数有限，actor权重确实变化。
   IPPO的21个actor和21个critic优化器独立。
3. 两个完整Hydra/CustomizedEnv入口分别以4累计步预算运行并正常退出，保存latest权重。
   日志：`outputs-2609/261028/ingolstadt21_mappo_entry_check.log`与`ingolstadt21_ippo_entry_check.log`。
   这些是短接口检查，不是首轮正式训练或学习效果结果。
4. Hydra配置展开通过；修改文件Ruff与ty检查通过。

检查命令：

```bash
uv run --with pytest python -m pytest -q script-2609/ingolstadt21_mappo/test_interfaces.py
uv run ruff check --fix packages/MMARL_custom/mmarl_custom/customized_envs/sumo_ingolstadt21 script-2609/ingolstadt21_mappo script-2609/ingolstadt21_ippo_dtde script-2609/ingolstadt21_video.py script-2609/ingolstadt7_smoke_video.py
uv run ty check --extra-search-path script-2609 packages/MMARL_custom/mmarl_custom/customized_envs/sumo_ingolstadt21 script-2609/ingolstadt21_mappo script-2609/ingolstadt21_ippo_dtde script-2609/ingolstadt21_video.py script-2609/ingolstadt7_smoke_video.py
```
