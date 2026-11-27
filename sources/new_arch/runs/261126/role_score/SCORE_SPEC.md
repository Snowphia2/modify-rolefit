# 贡献分与角色分档：替代 k-means 的做法

## 0. 一句话

不再“用聚类找三类”，改成 **先算一个有符号的贡献分，再按功能切三档**。
理由：两类变量都是连续的，k-means 必然切出三块；切出来的边界是几何结果，不是结构。

---

## 1. 输入

每个 run 目录下的 `signals.npz`（长时序）或 `fixed/signals.npz`（暂态）。

| 字段 | 必需 | 用途 |
|---|---|---|
| `time` | ✓ | 时间轴 |
| `power` | ✓ | 有功，形状 (T, N) |
| `theta` | ✓ | 机组相角（rad），形状 (T, N) |
| `frequency` | 可选 | 系统频率；没有就从 theta 推 |
| `soc` | 可选 | 储能剩余电量，形状 (T, 8) 会自动补齐 |
| `apparent` | 可选 | 视在功率，用来算电流裕度 |
| `active` | 可选 | 机组是否在线 |

---

## 2. 四个量

### 2.1 系统需求 `n(t)`（有符号）

```text
n(t) = −( f_sys(t) − f0 )        单位 Hz，正数表示"系统缺功率"
```

没有频率字段时退化为：

```text
n(t) = −sign( Σ_i ΔP_i(t) )      缺功率为 +1
```

### 2.2 出力支持 `p_i`（MW，有符号）

```text
ΔP_i(t) = P_i(t) − P_i^base                     基准取扰动前安静段
p_i = mean_t [ (ΔP_i(t) / P_i^base) · n(t) ]
```

> 正数 = 系统缺功率时它多送电（帮忙）；负数 = 系统缺功率时它反而少送（帮倒忙）。

### 2.3 相角支持 `a_i`（度，有符号）

```text
Δθ_i(t) = θ_i(t) − mean_j θ_j(t) − 基准值
t* = argmax_t |Δθ_i(t)|        取窗口内摆幅最大的时刻
a_i = Δθ_i(t*)                 保留符号
```

> 这是你原来 `np.ptp()` 丢掉的那一维：**摆向哪边**。

### 2.4 裕度 `h_i`（0–1）

```text
有 soc      → h = clip(soc, 0, 1)
否则有 apparent → h = 1 − S_i / S_i^rated
否则        → h = 0.5
离线        → h = 0
```

---

## 3. 贡献分

```text
s_i = tanh( ( 0.6 · p_i / σ_p  +  0.4 · a_i / σ_a ) / 2 )
```

- `σ_p`、`σ_a` 是**整段数据**的标准差（按 case 算一次）；
- **中心在 0，不按队内中位数**。这是和聚类最重要的区别：
  安静窗口里所有 `s_i ≈ 0`，标签全是 C，而不是被强行分出一个 P 和一个 L。

权重 0.6 / 0.4 的理由：出力是直接量，相角是旁证。可用 `--w-power/--w-angle` 改。

---

## 4. 分档

```text
L  if 离线  or  h < 0.10  or  s < −τ
P  if s ≥ τ  and  h ≥ 0.30
C  其余
τ = 0.25（默认）
```

注意：**分档规则是功能定义，不是拟合结果**。写论文时就按这个说法写，反而更难被攻击。

---

## 5. 一致性检验：这是角色，还是时刻？

只在 **存在非 C 标签** 的窗口上计算（安静窗口没有信息，算进去会让“时刻”假性占优）：

```text
unit_purity = 平均每台机在活跃窗口里最常出现的标签占比
time_purity = 平均每个活跃窗口里占比最高的标签占比
active_window_fraction = 有多少比例的窗口出现过非 C 标签
```

| 读数 | 结论 | 下一步 |
|---|---|---|
| `active_window_fraction` 很低（< 0.2） | 绝大多数时间没有角色 | 先调杠杆（容量/扰动），不是调聚类 |
| `unit_purity` 明显高 | 标签跟着机组走，是真角色 | 可以进提示词 |
| `time_purity` 明显高 | 标签跟着时刻走，是严重度标签 | 换特征或加非线性 |
| 两者接近 | 混合 | 看轨迹是否穿越区域 |

---

## 6. 运行

```bash
# 1) 先看演示，确认输出长什么样
python contribution_score.py --demo --out out_demo

# 2) 暂态工况（200 ms 窗，10 台 VSG）
python contribution_score.py \
    --run sources/new_arch/results/261120/fast_om_ieee39_mappo/fault16_power35_delayed \
    --window 0.2 --stride 0.1 --event-time 10.0 \
    --out out_transient

# 3) 长时序工况（30 s 窗，1–2 分钟一个快照）
python contribution_score.py \
    --run sources/new_arch/results/261125/fast_om_wind39_long/refined/wind_mild \
    --window 30 --stride 60 --event-time 0 --baseline-seconds 60 \
    --out out_long
```

输出：

```
scores.csv        每窗每机：dp_pct, angle_signed_deg, score, rank, headroom, role
summary.json      角色计数 + 一致性检验 + 判读
trajectories.png  (有功偏差, 有符号相角) 轨迹图 + 一致性柱状图
```

`--event-time` 之前的 `--baseline-seconds` 必须是**安静段**；否则基准被抬升，`ΔP` 全是负的（这是实际踩过的坑）。

---

## 7. 喂给提示词

不要只给 `P/C/L` 三个字母，给这四项：

```
角色: P
贡献分: 0.62   (队内排名 2/10)
裕度: 0.41
相角方向: +1.83°
```

理由：LLM 对“排名 2/10”比对一个硬标签更不容易被单点噪声带偏；而且审稿人问“标签准不准”时，你可以答“我们给的是连续分 + 排名，标签只是它的一个区间”。

---

## 8. 边界（写在论文 Limitations 里）

1. 测的是**已兑现的支撑**，不是**能力**；能力由 `h` 单独表示。
2. 它仍然不能替代 **M/D 敏感性实验**：分档告诉你“谁在出力”，不告诉你“改它的 M/D 有没有用”。两者是互补的两张表。
3. 相角在配网/弱网里信噪比低，`w_angle` 应调小；在输电网里可以调到 0.5。
