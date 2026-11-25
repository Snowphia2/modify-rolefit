# Overcooked Baseline Fixed 运行配置

修复版 baseline：优化超参数，解决策略崩溃问题。

## 修复内容

### 超参数优化

| 参数 | 原值 | 修复值 | 说明 |
|------|------|--------|------|
| `num_env_steps` | 40M | **2M** | 降低训练步数，避免过拟合 |
| `lr` | 0.001 | **0.0005** | 降低学习率，防止策略崩溃 |
| `critic_lr` | 0.0005 | **0.0002** | 降低 critic 学习率 |
| `actor_num_mini_batch` | 1 | **4** | 增加 mini_batch，提高稳定性 |
| `max_grad_norm` | 10.0 | **0.5** | 收紧梯度裁剪，防止梯度爆炸 |
| `ppo_epoch` | 10 | **5** | 减少 epoch，降低过拟合风险 |
| `use_linear_lr_decay` | False | **True** | 启用学习率衰减 |

## 问题诊断

原配置存在的问题：
1. **学习率过高**：0.001 对于 PPO 来说偏高，容易导致策略参数剧烈变化
2. **全量 mini_batch**：`actor_num_mini_batch=1` 意味着每次用全部数据更新，不稳定
3. **梯度裁剪太宽松**：`max_grad_norm=10.0` 无法有效防止梯度爆炸
4. **无学习率衰减**：后期训练时学习率仍然很高，容易崩溃
5. **训练步数过多**：40M 步远超参考示例（0.576M），容易过拟合

## 预期效果

- **0.5M 步**：应达到 300+ reward（与参考示例一致）
- **2M 步**：应稳定保持 300+ reward，不出现策略崩溃

## 使用方法

```bash
cd sources/new_arch/runs/260114/overcooked_baseline_fixed
uv run python config.py mode=train
```

## 参考

- 参考示例：`ARCHIVED/overcook_example/`
- 原配置：`sources/new_arch/runs/260102/overcooked_baseline/`
