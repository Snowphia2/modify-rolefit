# W/O Disturb Obs 消融实验实现总结

**日期**：2026-01-14 21:30  
**提交**：`d59f5a2` feat(ablation): 添加 w/o disturb obs 消融实验

## 需求背景

用户需要增加一个新的消融实验（ablation 4），用于验证"扰动相关观测"对模型性能的影响：

| 配置 | 零一二阶观测 | phase-reward | weight obs | one-hot obs | 观测维度 |
|------|-------------|-------------|------------|-------------|---------|
| 消融 1（baseline） | ❌ | ❌ | ❌ | ❌ | 31 维 |
| 消融 2（扩展 obs） | ✅ | ❌ | ✅ | ✅ | 38 维 |
| 消融 3（phase_reward）| ✅ | ✅ | ✅ | ✅ | 38 维 |
| **消融 4（w/o disturb）** | ✅ | ✅ | ❌ | ❌ | **34 维** |

## 实现方案

创建独立的 `customized_env`，完全隔离，不侵入现有代码。

### 文件结构

```
packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_wo_disturb_obs/
├── __init__.py                    # CustomizedEnv 类
├── exp_config.py                  # 配置类（继承 ContinuousEnvConfig）
├── entrypoint.py                  # Entrypoint 类
└── overrides/
    ├── __init__.py                # OverrideConfig
    ├── custom_interface.py        # 自定义 Interface
    └── mw_wo_disturb_env.py       # 核心：覆写观测逻辑

sources/new_arch/runs/260105/transient_continuous_ablation/
├── config_wo_disturb.py           # Hydra 入口配置（新增）
└── run_ablation.sh                # 更新，添加消融 4
```

### 核心实现

**`mw_wo_disturb_env.py`** 中的关键代码：

```python
class BipedalWalker(ContinuousBipedalWalker):
    def get_observation(self):
        # 直接调用基类获取原始 24 维观测
        original_obs = BipedalWalker_base.get_observation(self)
        
        # 只追加 vel/acc/phase（3 维）
        vel_norm = np.clip(self.env.package_angle_velocity / (2 * np.pi), -1.0, 1.0)
        acc_norm = np.clip(self.env.package_angle_acceleration / (4 * np.pi), -1.0, 1.0)
        phase = float(self.env.system_phase_code)
        
        return np.concatenate([original_obs, [vel_norm, acc_norm, phase]]).tolist()
    
    @property
    def observation_space(self):
        # 34 维 = 24 原始 + 7 邻居 + 3 vel/acc/phase
        return spaces.Box(low=-np.inf, high=np.inf, shape=(34,), dtype=np.float32)
```

### 观测维度对比

| 组件 | 原始 (31 维) | 扩展 (38 维) | W/O Disturb (34 维) |
|------|-------------|-------------|---------------------|
| walker 自身状态 | 24 | 24 | 24 |
| 邻居信息 | 7 | 7 | 7 |
| weight | - | 1 | - |
| outage one-hot | - | 3 | - |
| vel/acc/phase | - | 3 | 3 |

## 使用方法

```bash
# 运行消融实验 4
./run_ablation.sh 4

# 运行所有消融实验（包括新的实验 4）
./run_ablation.sh all
```

## 设计亮点

1. **完全隔离**：新代码在独立目录，不影响现有代码
2. **复用最大化**：继承 `ContinuousEnvConfig`，复用课程学习和 phase-reward 配置
3. **精准覆写**：只覆写 `BipedalWalker.get_observation()` 和 `observation_space`
4. **符合 Linus 哲学**：最小改动，消除特殊情况
