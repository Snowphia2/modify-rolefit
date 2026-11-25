"""
# TODO

## 算法
- [ ] MAPPO
- [ ] HAPPO
- [ ] HASAC
- [ ] AdvMARL
- [ ] STAB

## 环境
- [ ] Multiwalker
- [ ] MAPDN
- [ ] SUMO
- [ ] Overcooked

---

所有 checkpoint 定义

根据 checkpoints.md 定义所有值得记录的 checkpoint。
"""

from __future__ import annotations

from dataclasses import dataclass

from mmarl.framework.tools.checkpoint_eval import (
    TrainedCheckpointSpec,
    InteractiveSelector,
)
from mmarl.framework.core.configs.algo_id import AlgoId

# ════════════════════════════════════════════════════════════════
# ANCHOR Checkpoints定义
# ════════════════════════════════════════════════════════════════

# ANCHOR 0113
# Multiwalker ADV_MARL Baseline（compatible_obs + share_param=False）
MW_ADV_MARL_BASELINE_0113 = TrainedCheckpointSpec(
    name="mw_adv_marl_baseline_0113",
    path="/root/proj/2512-mmarl/mmarl_models/mw_adv_marl_baseline_0113/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260113/1120/38-962-pettingzoo_mw/train/result/models
    default_overrides=[
        "eval_env_cfg.baseline_compatible_obs=True",
        "eval_algo_cfg.algo.share_param=False",
    ],
)

# ANCHOR 0119
# ────────────────────────────────────────────────────────────────
# MAPDN Multi-Scale 系列 (0119/2229)
# ────────────────────────────────────────────────────────────────

# MAPDN Multi-Scale - case141 主实验
MAPDN_MULTI_SCALE_CASE141_0119 = TrainedCheckpointSpec(
    name="mapdn_multi_scale_case141_0119",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_multi_scale_case141_0119/models",
    module_path="sources.new_arch.runs.260118.mapdn_case141.config",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260119/2229/46-213-mapdn/train/result/models
    default_overrides=[],  # 主实验默认 extended_obs_enabled=True
)

# MAPDN Multi-Scale - case141 Baseline
MAPDN_MULTI_SCALE_CASE141_BASELINE_0119 = TrainedCheckpointSpec(
    name="mapdn_multi_scale_case141_baseline_0119",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_multi_scale_case141_baseline_0119/models",
    module_path="sources.new_arch.runs.260118.mapdn_case141_baseline.config",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260119/2229/50-303-mapdn/train/result/models
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",  # baseline 需要 compatible_obs
    ],
)

# MAPDN Multi-Scale - case322 主实验
MAPDN_MULTI_SCALE_CASE322_0119 = TrainedCheckpointSpec(
    name="mapdn_multi_scale_case322_0119",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_multi_scale_case322_0119/models",
    module_path="sources.new_arch.runs.260118.mapdn_case322.config",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260119/2229/48-225-mapdn/train/result/models
    default_overrides=[],  # 主实验默认 extended_obs_enabled=True
)

# MAPDN Multi-Scale - case322 Baseline
MAPDN_MULTI_SCALE_CASE322_BASELINE_0119 = TrainedCheckpointSpec(
    name="mapdn_multi_scale_case322_baseline_0119",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_multi_scale_case322_baseline_0119/models",
    module_path="sources.new_arch.runs.260118.mapdn_case322_baseline.config",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260119/2229/52-161-mapdn/train/result/models
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",  # baseline 需要 compatible_obs
    ],
)

# ANCHOR 0114
# Ablation: Phase Reward 无 Disturb Obs（MAPPO）
MW_ABLATION_PHASE_REWARD_WO_DISTURB_OBS_0114 = TrainedCheckpointSpec(
    name="mw_ablation_phase_reward_wo_disturb_obs_0114",
    path="/root/proj/2512-mmarl/mmarl_models/mw_ablation_phase_reward_wo_disturb_obs_0114/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260114/2141/01-205-pettingzoo_mw/train/result/models
    module_path="sources.new_arch.runs.260105.transient_continuous_ablation.config_wo_disturb",
    default_overrides=[],
)

# Split Outage Curriculum（HAPPO）
MW_SPLIT_OUTAGE_CURRICULUM_HAPPO_0114 = TrainedCheckpointSpec(
    name="mw_split_outage_curriculum_happo_0114",
    path="/root/proj/2512-mmarl/mmarl_models/mw_split_outage_curriculum_happo_0114/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260114/2144/51-907-pettingzoo_mw/train/result/models
    algo_id=AlgoId.HAPPO,
    default_overrides=["eval_env_cfg.baseline_compatible_obs=True"],
)

# ANCHOR 0115
# ────────────────────────────────────────────────────────────────
# SUMO Curriculum 系列 (0115/2213)
# ────────────────────────────────────────────────────────────────

# SUMO Curriculum - HASAC Baseline (0115)
SUMO_CURRICULUM_0115_HASAC = TrainedCheckpointSpec(
    name="sumo_curriculum_0115_hasac",
    path="/root/proj/2512-mmarl/mmarl_models/sumo_curriculum_0115_hasac/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260115/2213/09-198-sumo/train/result/models
    algo_id=AlgoId.HASAC,
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# ────────────────────────────────────────────────────────────────
# ────────────────────────────────────────────────────────────────
# MultiWalker HAPPO FALL_0 系列 (0116/2116)
# ────────────────────────────────────────────────────────────────

# MultiWalker HAPPO FALL_0 (0116)
# HAPPO baseline with fall_reward=0, terminate_on_fall=True
MW_HAPPO_FALL_0 = TrainedCheckpointSpec(
    name="mw_happo_fall_0",
    path="/root/proj/2512-mmarl/mmarl_models/mw_happo_fall_0/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/runs/260105/transient_continuous_ablation/logs/260116/2116/29-050-pettingzoo_mw/train/results/models
    algo_id=AlgoId.HAPPO,
    default_overrides=["eval_env_cfg.baseline_compatible_obs=True"],
)

# ANCHOR 0116
# ────────────────────────────────────────────────────────────────
# SUMO Curriculum 系列 (0116/1518)
# ────────────────────────────────────────────────────────────────

# SUMO Curriculum - HAPPO Baseline (0116)
SUMO_CURRICULUM_0116_HAPPO = TrainedCheckpointSpec(
    name="sumo_curriculum_0116_happo",
    path="/root/proj/2512-mmarl/mmarl_models/sumo_curriculum_0116_happo/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260116/1518/39-901-sumo/train/result/models
    algo_id=AlgoId.HAPPO,
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# SUMO Curriculum - MAPPO Baseline (0116)
SUMO_CURRICULUM_0116_MAPPO = TrainedCheckpointSpec(
    name="sumo_curriculum_0116_mappo",
    path="/root/proj/2512-mmarl/mmarl_models/sumo_curriculum_0116_mappo/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260116/1518/40-025-sumo/train/result/models
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# SUMO Curriculum - ADV_MARL (0116)
SUMO_CURRICULUM_0116_ADV_MARL = TrainedCheckpointSpec(
    name="sumo_curriculum_0116_adv_marl",
    path="/root/proj/2512-mmarl/mmarl_models/sumo_curriculum_0116_adv_marl/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260116/1518/40-190-sumo/train/result/models
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# SUMO Curriculum - Phase Reward (0116)
# 启用暂态奖励和扩展观测的版本
SUMO_CURRICULUM_0116_PHASE_REWARD = TrainedCheckpointSpec(
    name="sumo_curriculum_0116_phase_reward",
    path="/root/proj/2512-mmarl/mmarl_models/sumo_curriculum_0116_phase_reward/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260116/1518/40-348-sumo/train/result/models
    default_overrides=[],  # 默认启用 extended_obs 和 transient_reward
)

# ────────────────────────────────────────────────────────────────
# SUMO Curriculum Ablation 系列 (0116/1437)
# ────────────────────────────────────────────────────────────────

# SUMO Curriculum Ablation - W/O Phase (0116)
# 消融实验：去掉 phase indicator 和 phase reward
SUMO_CURRICULUM_ABLATION_0116_WO_PHASE = TrainedCheckpointSpec(
    name="sumo_curriculum_ablation_0116_wo_phase",
    path="/root/proj/2512-mmarl/mmarl_models/sumo_curriculum_ablation_0116_wo_phase/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260116/1437/36-471-sumo/train/result/models
    module_path="sources.new_arch.runs.260114.sumo_curriculum_ablation.config_wo_phase",
    default_overrides=[
        "",
    ],
)

# SUMO Curriculum Ablation - W/O Disturb (0116)
# 消融实验：去掉 disturb observation（t_max 和 dt_max）
SUMO_CURRICULUM_ABLATION_0116_WO_DISTURB = TrainedCheckpointSpec(
    name="sumo_curriculum_ablation_0116_wo_disturb",
    path="/root/proj/2512-mmarl/mmarl_models/sumo_curriculum_ablation_0116_wo_disturb/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260116/1437/36-754-sumo/train/result/models
    module_path="sources.new_arch.runs.260114.sumo_curriculum_ablation.config_wo_disturb",
    default_overrides=[
        "",
    ],
)

# ────────────────────────────────────────────────────────────────
# MultiWalker Variable N Curriculum 系列 (0116/2322)
# ────────────────────────────────────────────────────────────────

# MultiWalker Variable N Curriculum - n=2 (0116)
MW_VARIABLE_N_CURRICULUM_0116_N2 = TrainedCheckpointSpec(
    name="mw_variable_n_curriculum_0116_n2",
    path="/root/proj/2512-mmarl/mmarl_models/mw_variable_n_curriculum_0116_n2/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260116/2322/31-645-pettingzoo_mw/train/result/models
    module_path="sources.new_arch.runs.260116.variable_n_curriculum.config_n2",
    default_overrides=[],
)

# MultiWalker Variable N Curriculum - n=5 (0116)
MW_VARIABLE_N_CURRICULUM_0116_N5 = TrainedCheckpointSpec(
    name="mw_variable_n_curriculum_0116_n5",
    path="/root/proj/2512-mmarl/mmarl_models/mw_variable_n_curriculum_0116_n5/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260116/2322/31-943-pettingzoo_mw/train/result/models
    module_path="sources.new_arch.runs.260116.variable_n_curriculum.config_n5",
    default_overrides=[],
)

# MultiWalker Variable N Curriculum - n=6 (0116)
MW_VARIABLE_N_CURRICULUM_0116_N6 = TrainedCheckpointSpec(
    name="mw_variable_n_curriculum_0116_n6",
    path="/root/proj/2512-mmarl/mmarl_models/mw_variable_n_curriculum_0116_n6/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260116/2322/31-864-pettingzoo_mw/train/result/models
    module_path="sources.new_arch.runs.260116.variable_n_curriculum.config_n6",
    default_overrides=[],
)

# MultiWalker Variable N Curriculum - n=7 (0116)
MW_VARIABLE_N_CURRICULUM_0116_N7 = TrainedCheckpointSpec(
    name="mw_variable_n_curriculum_0116_n7",
    path="/root/proj/2512-mmarl/mmarl_models/mw_variable_n_curriculum_0116_n7/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260116/2322/31-817-pettingzoo_mw/train/result/models
    module_path="sources.new_arch.runs.260116.variable_n_curriculum.config_n7",
    default_overrides=[],
)

# MultiWalker Variable N Curriculum - n=8 (0116)
MW_VARIABLE_N_CURRICULUM_0116_N8 = TrainedCheckpointSpec(
    name="mw_variable_n_curriculum_0116_n8",
    path="/root/proj/2512-mmarl/mmarl_models/mw_variable_n_curriculum_0116_n8/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260116/2322/31-888-pettingzoo_mw/train/result/models
    module_path="sources.new_arch.runs.260116.variable_n_curriculum.config_n8",
    default_overrides=[],
)

# MultiWalker Variable N Curriculum - n=9 (0116)
MW_VARIABLE_N_CURRICULUM_0116_N9 = TrainedCheckpointSpec(
    name="mw_variable_n_curriculum_0116_n9",
    path="/root/proj/2512-mmarl/mmarl_models/mw_variable_n_curriculum_0116_n9/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260116/2322/31-823-pettingzoo_mw/train/result/models
    module_path="sources.new_arch.runs.260116.variable_n_curriculum.config_n9",
    default_overrides=[],
)

# ────────────────────────────────────────────────────────────────
# MultiWalker Scale-N Baseline 系列 (0119/0939)
# ────────────────────────────────────────────────────────────────

MW_MAPPO_0119_SCALE_N2_BASELINE = TrainedCheckpointSpec(
    name="mw_mappo_0119_scale_n2_baseline",
    path="/root/proj/2512-mmarl/mmarl_models/mw_mappo_0119_scale_n2_baseline/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260119/0939/25-341-pettingzoo_mw/train/result/models
    module_path="sources.new_arch.runs.260116.variable_n_curriculum.config_n2_baseline",
    default_overrides=["eval_env_cfg.baseline_compatible_obs=True"],
)

MW_MAPPO_0119_SCALE_N5_BASELINE = TrainedCheckpointSpec(
    name="mw_mappo_0119_scale_n5_baseline",
    path="/root/proj/2512-mmarl/mmarl_models/mw_mappo_0119_scale_n5_baseline/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260119/0939/25-094-pettingzoo_mw/train/result/models
    module_path="sources.new_arch.runs.260116.variable_n_curriculum.config_n5_baseline",
    default_overrides=["eval_env_cfg.baseline_compatible_obs=True"],
)

MW_MAPPO_0119_SCALE_N6_BASELINE = TrainedCheckpointSpec(
    name="mw_mappo_0119_scale_n6_baseline",
    path="/root/proj/2512-mmarl/mmarl_models/mw_mappo_0119_scale_n6_baseline/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260119/0939/25-220-pettingzoo_mw/train/result/models
    module_path="sources.new_arch.runs.260116.variable_n_curriculum.config_n6_baseline",
    default_overrides=["eval_env_cfg.baseline_compatible_obs=True"],
)

MW_MAPPO_0119_SCALE_N7_BASELINE = TrainedCheckpointSpec(
    name="mw_mappo_0119_scale_n7_baseline",
    path="/root/proj/2512-mmarl/mmarl_models/mw_mappo_0119_scale_n7_baseline/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260119/0939/25-610-pettingzoo_mw/train/result/models
    module_path="sources.new_arch.runs.260116.variable_n_curriculum.config_n7_baseline",
    default_overrides=["eval_env_cfg.baseline_compatible_obs=True"],
)

MW_MAPPO_0119_SCALE_N8_BASELINE = TrainedCheckpointSpec(
    name="mw_mappo_0119_scale_n8_baseline",
    path="/root/proj/2512-mmarl/mmarl_models/mw_mappo_0119_scale_n8_baseline/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260119/0939/25-754-pettingzoo_mw/train/result/models
    module_path="sources.new_arch.runs.260116.variable_n_curriculum.config_n8_baseline",
    default_overrides=["eval_env_cfg.baseline_compatible_obs=True"],
)

MW_MAPPO_0119_SCALE_N9_BASELINE = TrainedCheckpointSpec(
    name="mw_mappo_0119_scale_n9_baseline",
    path="/root/proj/2512-mmarl/mmarl_models/mw_mappo_0119_scale_n9_baseline/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260119/0939/25-542-pettingzoo_mw/train/result/models
    module_path="sources.new_arch.runs.260116.variable_n_curriculum.config_n9_baseline",
    default_overrides=["eval_env_cfg.baseline_compatible_obs=True"],
)
# SUMO Phase Curriculum Sweep Best (0116)
# 分阶段强化学习 sweep 得到的最佳模型
SUMO_PHASE_0116_SWEEP_BEST = TrainedCheckpointSpec(
    name="sumo_phase_0116_sweep_best",
    path="/root/proj/2512-mmarl/mmarl_models/sumo_phase_0116_sweep_best/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260116/2316/48-165-sumo/train/result/models
    module_path="sources.new_arch.runs.260114.sumo_curriculum.config_phase",
    default_overrides=[],  # 默认启用 extended_obs 和 transient_reward
)

# 分阶段强化学习
SPLIT_WEIGHT_CURRICULUM = TrainedCheckpointSpec(
    name="split_weight_curriculum",
    path="/root/proj/2512-mmarl/mmarl_models/split_weight_curriculum/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260112/2041/17-501-pettingzoo_mw/train/result/models
    default_overrides=[],
)  # eval_reward一度2800
SPLIT_WEIGHT_CURRICULUM_OUTAGE = TrainedCheckpointSpec(
    name="split_weight_curriculum_outage",
    path="/root/proj/2512-mmarl/mmarl_models/split_weight_curriculum_outage/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260113/2156/54-639-pettingzoo_mw/train/result/models
    default_overrides=[],
)  # eval_reward一度2800

# 课程学习baseline (HAPPO)
CURRICULUM_BASELINE_HAPPO = TrainedCheckpointSpec(
    name="curriculum_baseline_happo",
    path="/root/proj/2512-mmarl/mmarl_models/curriculum_baseline_happo/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260112/2030/17-408-pettingzoo_mw/train/result/models
    algo_id=AlgoId.HAPPO,
    default_overrides=["eval_env_cfg.baseline_compatible_obs=True"],
)

# 课程学习baseline (MAPPO)
CURRICULUM_BASELINE_MAPPO = TrainedCheckpointSpec(
    name="curriculum_baseline_mappo",
    path="/root/proj/2512-mmarl/mmarl_models/curriculum_baseline_mappo/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260112/2030/07-962-pettingzoo_mw/train/result/models
    default_overrides=["eval_env_cfg.baseline_compatible_obs=True"],
)


# ANCHOR Multiwalker checkpoint
# 最好的 baseline，做过课程学习的(在004)
# 涌现了跑步能力的
BASELINE_RUN_FAST = TrainedCheckpointSpec(
    name="baseline_run_fast",
    path="/root/proj/2512-mmarl/mmarl_models/baseline_run_fast/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260104/2131/56-146-pettingzoo_mw/train/result/models
    default_overrides=["eval_env_cfg.baseline_compatible_obs=True"],
)
# 普通前进模式的
BASELINE_NORMAL = TrainedCheckpointSpec(
    name="baseline_normal",
    path="/root/proj/2512-mmarl/mmarl_models/baseline_normal/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260105/0754/15-029-pettingzoo_mw/train/result/models
    default_overrides=["eval_env_cfg.baseline_compatible_obs=True"],
)

# sweep得到的baseline
MW_OLD_SWEEP_BEST = TrainedCheckpointSpec(
    name="mw_old_sweep_best",
    path="/root/proj/2512-mmarl/mmarl_models/mw_old_sweep_best/models",
    # 原路径: /root/proj/2512-mmarl/results/models/handpicked/mw/pettingzoo_mw/multiwalker/mappo/best/models
    default_overrides=["eval_env_cfg.baseline_compatible_obs=True"],
)
MW_OLD_HAPPO_BEST = TrainedCheckpointSpec(
    name="mw_old_happo_best",
    path="/root/proj/2512-mmarl/mmarl_models/mw_old_happo_best/models",
    # 原路径: /root/proj/2512-mmarl/results/models/handpicked/mw/pettingzoo_mw/multiwalker/happo/best/seed-00001-2025-07-23-16-40-43-441/models
    algo_id=AlgoId.HAPPO,
    default_overrides=["eval_env_cfg.baseline_compatible_obs=True"],
)
MW_OLD_HASAC_BEST = TrainedCheckpointSpec(
    name="mw_old_hasac_best",
    path="/root/proj/2512-mmarl/mmarl_models/mw_old_hasac_best/models",
    # 原路径: /root/proj/2512-mmarl/results/models/handpicked/mw/pettingzoo_mw/multiwalker/hasac/best/seed-00001-2025-07-25-16-28-45-896/models
    algo_id=AlgoId.HASAC,
    default_overrides=["eval_env_cfg.baseline_compatible_obs=True"],
)


# ════════════════════════════════════════════════════════════════
# Transient Reward Checkpoints
# ════════════════════════════════════════════════════════════════

# 全套下最好的
TRANSIENT_REWARD_BEST = TrainedCheckpointSpec(
    name="transient_reward_best",
    path="/root/proj/2512-mmarl/mmarl_models/transient_reward_best/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260104/1839/10-536-pettingzoo_mw/train/result/models
    default_overrides=[],
)

# ════════════════════════════════════════════════════════════════
# Transient Continuous Checkpoints
# ════════════════════════════════════════════════════════════════

# 没经过课程学习，但是保留了obs和reward的
TRANSIENT_CONTINUOUS_ABLATION = TrainedCheckpointSpec(
    name="ab(no env; +obs, rew)",
    path="/root/proj/2512-mmarl/mmarl_models/transient_continuous_ablation/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260106/1042/41-951-pettingzoo_mw/train/result/models
    default_overrides=[],
)

# ════════════════════════════════════════════════════════════════
# Fixed Hyperparameters Checkpoints
# ════════════════════════════════════════════════════════════════

# 固定超参数的三个
# 普通obs，普通reward
FIXED_HYPER_NORMAL_OBS_NORMAL_REWARD = TrainedCheckpointSpec(
    name="fixed_hyper_normal_obs_normal_reward",
    path="/root/proj/2512-mmarl/mmarl_models/fixed_hyper_normal_obs_normal_reward/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260105/1941/41-444-pettingzoo_mw/train/result/models
    default_overrides=["eval_env_cfg.baseline_compatible_obs=True"],
)

# ext-obs，普通reward
FIXED_HYPER_EXT_OBS_NORMAL_REWARD = TrainedCheckpointSpec(
    name="fixed_hyper_ext_obs_normal_reward",
    path="/root/proj/2512-mmarl/mmarl_models/fixed_hyper_ext_obs_normal_reward/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260105/1941/41-543-pettingzoo_mw/train/result/models
    default_overrides=[],
)

# ext-obs，phase-reward
FIXED_HYPER_EXT_OBS_PHASE_REWARD = TrainedCheckpointSpec(
    name="fixed_hyper_ext_obs_phase_reward",
    path="/root/proj/2512-mmarl/mmarl_models/fixed_hyper_ext_obs_phase_reward/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260105/1941/41-504-pettingzoo_mw/train/result/models
    default_overrides=[],
)

# ════════════════════════════════════════════════════════════════
# Phase2 Checkpoints
# ════════════════════════════════════════════════════════════════

# 先40，又20的
PHASE2_20M = TrainedCheckpointSpec(
    name="phase2_20m",
    path="/root/proj/2512-mmarl/mmarl_models/phase2_20m/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260107/1209/58-521-pettingzoo_mw/train/result/models
    default_overrides=[],
)
# 先40，又20的
MW_ADV_MARL = TrainedCheckpointSpec(
    name="mw_adv_marl",
    path="/root/proj/2512-mmarl/mmarl_models/mw_adv_marl/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260111/2031/00-404-pettingzoo_mw/train/result/models
    default_overrides=[
        "eval_env_cfg.baseline_compatible_obs=True",
        "eval_algo_cfg.algo.share_param=False",
    ],
)
# ANCHOR MAPDN checkpoint
# ════════════════════════════════════════════════════════════════
# MAPDN Checkpoints
# ════════════════════════════════════════════════════════════════

# MAPDN 原始 Baseline (Best)
MAPDN_BASELINE_RAW = TrainedCheckpointSpec(
    name="mapdn_baseline_raw",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_baseline_raw/models",
    # 原路径: /root/proj/2512-mmarl/results/models/handpicked/mapdn/best/mapdn/mapdn/mappo/mappo_raw/seed-00001-2025-07-26-12-11-16-767/models
    default_overrides=[
        "eval_env_cfg.transient_reward_enabled=False",
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# MAPDN 原始 Baseline - HAPPO
MAPDN_BASELINE_RAW_HAPPO = TrainedCheckpointSpec(
    name="mapdn_baseline_raw_happo",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_baseline_raw_happo/models",
    # 原路径: /root/proj/2512-mmarl/results/models/handpicked/mapdn/best/mapdn/mapdn/happo/best/seed-00001-2025-07-26-09-37-39-965/models
    algo_id=AlgoId.HAPPO,
    default_overrides=[
        "eval_env_cfg.transient_reward_enabled=False",
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# MAPDN 原始 Baseline - HASAC
MAPDN_BASELINE_RAW_HASAC = TrainedCheckpointSpec(
    name="mapdn_baseline_raw_hasac",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_baseline_raw_hasac/models",
    # 原路径: /root/proj/2512-mmarl/results/models/handpicked/mapdn/best/mapdn/mapdn/hasac/best/seed-00001-2025-07-30-07-17-34-102/models
    algo_id=AlgoId.HASAC,
    default_overrides=[
        "eval_env_cfg.transient_reward_enabled=False",
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)


# MAPDN Phase Reward
MAPDN_PHASE_REWARD = TrainedCheckpointSpec(
    name="mapdn_phase_reward",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_phase_reward/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/runs/260109/mapdn_transient/logs/260110/2319/57-945-mapdn/train/results/models
    default_overrides=[
        "eval_env_cfg.transient_reward_enabled=False",
        "eval_env_cfg.extended_obs_enabled=True",
    ],
)

# ────────────────────────────────────────────────────────────────
# MAPDN Transient 1M 系列 (0113)
# ────────────────────────────────────────────────────────────────

# MAPDN Transient 1M - MAPPO Baseline
MAPDN_TRANSIENT_1M_MAPPO_BASELINE = TrainedCheckpointSpec(
    name="mapdn_transient_1m_mappo_baseline",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_transient_1m_mappo_baseline/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260113/2245/11-548-mapdn/train/result/models
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# MAPDN Transient 1M - HAPPO Baseline
MAPDN_TRANSIENT_1M_HAPPO_BASELINE = TrainedCheckpointSpec(
    name="mapdn_transient_1m_happo_baseline",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_transient_1m_happo_baseline/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260113/2245/11-927-mapdn/train/result/models
    algo_id=AlgoId.HAPPO,
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# MAPDN Transient 1M - ADV_MARL Baseline
MAPDN_TRANSIENT_1M_ADV_MARL_BASELINE = TrainedCheckpointSpec(
    name="mapdn_transient_1m_adv_marl_baseline",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_transient_1m_adv_marl_baseline/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260113/2245/11-978-mapdn/train/result/models
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# MAPDN Transient 1M - Phase (STAB)
MAPDN_TRANSIENT_1M_PHASE = TrainedCheckpointSpec(
    name="mapdn_transient_1m_phase",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_transient_1m_phase/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260113/2245/12-239-mapdn/train/result/models
    #   # /root/proj/2512-mmarl/sources/new_arch/runs/260113/mapdn_transient_1m/config_phase.py
    module_path="sources.new_arch.runs.260113.mapdn_transient_1m.config_phase",
    default_overrides=[],
)

# ────────────────────────────────────────────────────────────────
# MAPDN Transient 1M 系列 - 0114 版本 (2M steps)
# ────────────────────────────────────────────────────────────────

# MAPDN Transient 1M - HASAC Baseline (0114)
MAPDN_TRAN_1M_0114_HASAC = TrainedCheckpointSpec(
    name="mapdn_tran_1m_0114_hasac",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_tran_1m_0114_hasac/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260114/1219/10-214-mapdn/train/result/models
    algo_id=AlgoId.HASAC,
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# MAPDN Transient 1M - HAPPO Baseline (0114)
MAPDN_TRAN_1M_0114_HAPPO = TrainedCheckpointSpec(
    name="mapdn_tran_1m_0114_happo",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_tran_1m_0114_happo/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260114/1219/10-296-mapdn/train/result/models
    algo_id=AlgoId.HAPPO,
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# MAPDN Transient 1M - ADV_MARL (0114)
MAPDN_TRAN_1M_0114_ADV_MARL = TrainedCheckpointSpec(
    name="mapdn_tran_1m_0114_adv_marl",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_tran_1m_0114_adv_marl/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260114/1219/10-311-mapdn/train/result/models
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
        "eval_algo_cfg.algo.share_param=False",
    ],
)

# MAPDN Transient 1M - MADDPG Baseline (0114)
MAPDN_TRAN_1M_0114_MADDPG = TrainedCheckpointSpec(
    name="mapdn_tran_1m_0114_maddpg",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_tran_1m_0114_maddpg/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260114/1219/10-439-mapdn/train/result/models
    algo_id=AlgoId.MADDPG,
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# MAPDN Transient 1M - MAPPO Baseline (0114)
MAPDN_TRAN_1M_0114_MAPPO = TrainedCheckpointSpec(
    name="mapdn_tran_1m_0114_mappo",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_tran_1m_0114_mappo/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260114/1219/10-447-mapdn/train/result/models
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# MAPDN Transient 1M - Phase (STAB) (0114)
MAPDN_TRAN_1M_0114_PHASE = TrainedCheckpointSpec(
    name="mapdn_tran_1m_0114_phase",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_tran_1m_0114_phase/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260114/1219/10-570-mapdn/train/result/models
    default_overrides=[],
)

# ────────────────────────────────────────────────────────────────
# MAPDN Transient Curriculum 系列 (0114/1304)
# ────────────────────────────────────────────────────────────────

# MAPDN Curriculum - HAPPO Baseline (0114)
MAPDN_CURRICULUM_0114_HAPPO = TrainedCheckpointSpec(
    name="mapdn_curriculum_0114_happo",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_curriculum_0114_happo/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260114/1304/45-555-mapdn/train/result/models
    algo_id=AlgoId.HAPPO,
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# MAPDN Curriculum - Config Phase / STAB (0114)
MAPDN_CURRICULUM_0114_STAB = TrainedCheckpointSpec(
    name="mapdn_curriculum_0114_stab",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_curriculum_0114_stab/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260114/1304/45-603-mapdn/train/result/models
    module_path="sources.new_arch.runs.260113.mapdn_transient_curriculum.config_phase",
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=True"
    ],  # ext_obs=True, transient_reward=True
)

# MAPDN Curriculum - MAPPO Baseline (0114)
MAPDN_CURRICULUM_0114_MAPPO = TrainedCheckpointSpec(
    name="mapdn_curriculum_0114_mappo",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_curriculum_0114_mappo/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260114/1304/45-695-mapdn/train/result/models
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# MAPDN Curriculum - HASAC Baseline (0114)
MAPDN_CURRICULUM_0114_HASAC = TrainedCheckpointSpec(
    name="mapdn_curriculum_0114_hasac",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_curriculum_0114_hasac/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260114/1304/45-711-mapdn/train/result/models
    algo_id=AlgoId.HASAC,
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# MAPDN Curriculum - ADV_MARL (0114)
MAPDN_CURRICULUM_0114_ADV_MARL = TrainedCheckpointSpec(
    name="mapdn_curriculum_0114_adv_marl",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_curriculum_0114_adv_marl/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260114/1304/45-738-mapdn/train/result/models
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
        "eval_algo_cfg.algo.share_param=False",
    ],
)

# MAPDN Curriculum - MADDPG Baseline (0114)
MAPDN_CURRICULUM_0114_MADDPG = TrainedCheckpointSpec(
    name="mapdn_curriculum_0114_maddpg",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_curriculum_0114_maddpg/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260114/1304/45-776-mapdn/train/result/models
    algo_id=AlgoId.MADDPG,
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# ────────────────────────────────────────────────────────────────
# MAPDN Transient Curriculum 系列 (0115/1808)
# ────────────────────────────────────────────────────────────────

# MAPDN Curriculum - HAPPO Baseline (0115)
MAPDN_CURRICULUM_0115_HAPPO = TrainedCheckpointSpec(
    name="mapdn_curriculum_0115_happo",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_curriculum_0115_happo/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260115/1808/36-531-mapdn/train/result/models
    algo_id=AlgoId.HAPPO,
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# MAPDN Curriculum - Config Phase / STAB (0115)
MAPDN_CURRICULUM_0115_STAB = TrainedCheckpointSpec(
    name="mapdn_curriculum_0115_stab",
    # path="/root/proj/2512-mmarl/sources/new_arch/results/260115/1808/37-189-mapdn/train/result/models",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_curriculum_0115_stab/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260118/0111/09-102-mapdn/train/result/models
    module_path="sources.new_arch.runs.260113.mapdn_transient_curriculum.config_phase",
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=True"
    ],  # ext_obs=True, transient_reward=True
)

# MAPDN Curriculum - MAPPO Baseline (0115)
MAPDN_CURRICULUM_0115_MAPPO = TrainedCheckpointSpec(
    name="mapdn_curriculum_0115_mappo",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_curriculum_0115_mappo/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260115/1808/37-017-mapdn/train/result/models
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# MAPDN Curriculum - HASAC Baseline (0115)
MAPDN_CURRICULUM_0115_HASAC = TrainedCheckpointSpec(
    name="mapdn_curriculum_0115_hasac",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_curriculum_0115_hasac/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260115/1808/36-732-mapdn/train/result/models
    algo_id=AlgoId.HASAC,
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# MAPDN Curriculum - ADV_MARL (0115)
MAPDN_CURRICULUM_0115_ADV_MARL = TrainedCheckpointSpec(
    name="mapdn_curriculum_0115_adv_marl",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_curriculum_0115_adv_marl/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260115/1808/36-830-mapdn/train/result/models
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
        "eval_algo_cfg.algo.share_param=False",
    ],
)

# MAPDN Curriculum - MADDPG Baseline (0115)
MAPDN_CURRICULUM_0115_MADDPG = TrainedCheckpointSpec(
    name="mapdn_curriculum_0115_maddpg",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_curriculum_0115_maddpg/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260115/1808/36-956-mapdn/train/result/models
    algo_id=AlgoId.MADDPG,
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# ────────────────────────────────────────────────────────────────
# MAPDN Transient Curriculum 系列 (0118/2031)
# ────────────────────────────────────────────────────────────────

# MAPDN Curriculum - Phase (0118)
MAPDN_CURR_PHASE_0118 = TrainedCheckpointSpec(
    name="mapdn_curr_phase_0118",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_curr_phase_0118/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/runs/260113/mapdn_transient_curriculum/logs/260119/0931/10-218-mapdn/train/results/models
    #     /root/proj/2512-mmarl/sources/new_arch/runs/260113/mapdn_transient_curriculum/logs/260119/0931/10-218-mapdn/train/results/models
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=True",
    ],
)

# MAPDN Curriculum - MAPPO Baseline (0118)
MAPDN_CURR_BASELINE_MAPPO_0118 = TrainedCheckpointSpec(
    name="mapdn_curr_baseline_mappo_0118",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_curr_baseline_mappo_0118/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260118/1326/21-934-mapdn/train/result/models
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# MAPDN Curriculum - HAPPO Baseline (0118)
MAPDN_CURR_BASELINE_HAPPO_0118 = TrainedCheckpointSpec(
    name="mapdn_curr_baseline_happo_0118",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_curr_baseline_happo_0118/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260118/1326/22-359-mapdn/train/result/models
    algo_id=AlgoId.HAPPO,
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# MAPDN Curriculum - HASAC Baseline (0118)
MAPDN_CURR_BASELINE_HASAC_0118 = TrainedCheckpointSpec(
    name="mapdn_curr_baseline_hasac_0118",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_curr_baseline_hasac_0118/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260118/1326/21-459-mapdn/train/result/models
    algo_id=AlgoId.HASAC,
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# MAPDN Curriculum - ADV_MARL Baseline (0118)
MAPDN_CURR_BASELINE_ADV_MARL_0118 = TrainedCheckpointSpec(
    name="mapdn_curr_baseline_adv_marl_0118",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_curr_baseline_adv_marl_0118/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260118/1326/21-499-mapdn/train/result/models
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=False",
        "eval_algo_cfg.algo.share_param=False",
    ],
)

# ────────────────────────────────────────────────────────────────
# MAPDN Curriculum Ablation 系列 (0116/1708)
# ────────────────────────────────────────────────────────────────

# MAPDN Curriculum Ablation - W/O Phase (0116)
# 消融实验：去掉 phase indicator 和 phase reward（保留 voltage 和 dv 观测）
MAPDN_CURRICULUM_ABLATION_0116_WO_PHASE = TrainedCheckpointSpec(
    name="mapdn_curriculum_ablation_0116_wo_phase",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_curriculum_ablation_0116_wo_phase/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260116/1708/13-680-mapdn/train/result/models
    module_path="sources.new_arch.runs.260116.mapdn_curriculum_ablation.config_wo_phase",
    default_overrides=[],
)

# MAPDN Curriculum Ablation - W/O Transient Obs (0116)
# 消融实验：去掉暂态观测（voltage 和 dv），只保留 phase
MAPDN_CURRICULUM_ABLATION_0116_WO_TRANSIENT_OBS = TrainedCheckpointSpec(
    name="mapdn_curriculum_ablation_0116_wo_transient_obs",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_curriculum_ablation_0116_wo_transient_obs/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260116/1708/13-839-mapdn/train/result/models
    module_path="sources.new_arch.runs.260116.mapdn_curriculum_ablation.config_wo_transient_obs",
    default_overrides=[],
)

# ANCHOR 0121
# ────────────────────────────────────────────────────────────────
# MultiWalker No Outage Phase 系列 (0121)
# ────────────────────────────────────────────────────────────────

# MultiWalker No Outage Phase (0121)
# 无 Outage 连续暂态环境，Phase Reward 训练
MW_NO_OUTAGE_PHASE_0121 = TrainedCheckpointSpec(
    name="mw_no_outage_phase_0121",
    path="/root/proj/2512-mmarl/mmarl_models/mw_no_outage_phase_0121/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/runs/260120/multiwalker_transient_continuous_no_outage/logs/260120/2342/09-084-pettingzoo_mw/train/results/models
    module_path="sources.new_arch.runs.260120.multiwalker_transient_continuous_no_outage.config",
    default_overrides=[],
)

# ANCHOR SUMO checkpoint
# ════════════════════════════════════════════════════════════════
# SUMO Checkpoints
# ════════════════════════════════════════════════════════════════

# SUMO 原始 Baseline (MAPPO)
SUMO_BASELINE_RAW = TrainedCheckpointSpec(
    name="sumo_baseline_raw",
    path="/root/proj/2512-mmarl/mmarl_models/sumo_baseline_raw/models",
    # 原路径: /root/proj/2512-mmarl/results/models/handpicked/sumo/max_reward/sumo/sumo/mappo/best/seed-00001-2025-07-27-07-42-51-032/models
    default_overrides=[
        "eval_env_cfg.transient_reward_enabled=False",
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# SUMO 原始 Baseline - HAPPO
SUMO_BASELINE_RAW_HAPPO = TrainedCheckpointSpec(
    name="sumo_baseline_raw_happo",
    path="/root/proj/2512-mmarl/mmarl_models/sumo_baseline_raw_happo/models",
    # 原路径: /root/proj/2512-mmarl/results/models/handpicked/sumo/max_reward/sumo/sumo/happo/best/seed-00001-2025-07-29-10-19-36-392/models
    algo_id=AlgoId.HAPPO,
    default_overrides=[
        "eval_env_cfg.transient_reward_enabled=False",
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# SUMO 原始 Baseline - HASAC
SUMO_BASELINE_RAW_HASAC = TrainedCheckpointSpec(
    name="sumo_baseline_raw_hasac",
    path="/root/proj/2512-mmarl/mmarl_models/sumo_baseline_raw_hasac/models",
    # 原路径: /root/proj/2512-mmarl/results/models/handpicked/sumo/max_reward/sumo/sumo/hasac/best/seed-00001-2025-07-29-20-41-59-589/models
    algo_id=AlgoId.HASAC,
    default_overrides=[
        "eval_env_cfg.transient_reward_enabled=False",
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# ────────────────────────────────────────────────────────────────
# SUMO Multi-Scale Variant 系列 (0119/0636)
# ────────────────────────────────────────────────────────────────

# SUMO Variant 2x2
SUMO_VARIANT_2X2_0119 = TrainedCheckpointSpec(
    name="sumo_variant_2x2",
    path="/root/proj/2512-mmarl/mmarl_models/sumo_variant_2x2/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260119/0636/25-456-sumo/train/result/models
    module_path="sources.new_arch.runs.260118.sumo_2x2.config",
    default_overrides=[],
)

# SUMO Variant 2x2 Baseline
SUMO_VARIANT_2X2_BASELINE_0119 = TrainedCheckpointSpec(
    name="sumo_variant_2x2_baseline",
    path="/root/proj/2512-mmarl/mmarl_models/sumo_variant_2x2_baseline/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260119/0636/29-547-sumo/train/result/models
    module_path="sources.new_arch.runs.260118.sumo_2x2_baseline.config",
    default_overrides=[
        "eval_env_cfg.transient_reward_enabled=False",
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# SUMO Variant 3x3
SUMO_VARIANT_3X3_0119 = TrainedCheckpointSpec(
    name="sumo_variant_3x3",
    path="/root/proj/2512-mmarl/mmarl_models/sumo_variant_3x3/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260119/0636/27-614-sumo/train/result/models
    module_path="sources.new_arch.runs.260118.sumo_3x3.config",
    default_overrides=[],
)

# SUMO Variant 3x3 Baseline
SUMO_VARIANT_3X3_BASELINE_0119 = TrainedCheckpointSpec(
    name="sumo_variant_3x3_baseline",
    path="/root/proj/2512-mmarl/mmarl_models/sumo_variant_3x3_baseline/models",
    # 原路径: /root/proj/2512-mmarl/sources/new_arch/results/260119/0636/31-547-sumo/train/result/models
    module_path="sources.new_arch.runs.260118.sumo_3x3_baseline.config",
    default_overrides=[
        "eval_env_cfg.transient_reward_enabled=False",
        "eval_env_cfg.extended_obs_enabled=False",
    ],
)

# ════════════════════════════════════════════════════════════════
# 导出所有 checkpoint
# ════════════════════════════════════════════════════════════════

ALL_CHECKPOINTS = {
    # ────────────────────────────────────────────────────────────────
    # MultiWalker
    # ────────────────────────────────────────────────────────────────
    "split_weight_curriculum_outage": SPLIT_WEIGHT_CURRICULUM_OUTAGE,
    "baseline_run_fast": BASELINE_RUN_FAST,
    "baseline_normal": BASELINE_NORMAL,
    "transient_reward_best": TRANSIENT_REWARD_BEST,
    "transient_continuous_ablation": TRANSIENT_CONTINUOUS_ABLATION,
    "fixed_hyper_ext_obs_phase_reward": FIXED_HYPER_EXT_OBS_PHASE_REWARD,
    "phase2_20m": PHASE2_20M,
    "mw_old_sweep_best": MW_OLD_SWEEP_BEST,
    "mw_adv_marl": MW_ADV_MARL,
    "mw_old_happo_best": MW_OLD_HAPPO_BEST,
    "mw_old_hasac_best": MW_OLD_HASAC_BEST,
    "split_weight_curriculum": SPLIT_WEIGHT_CURRICULUM,
    "curriculum_baseline_happo": CURRICULUM_BASELINE_HAPPO,
    "curriculum_baseline_mappo": CURRICULUM_BASELINE_MAPPO,
    # MultiWalker (0113)
    "mw_adv_marl_baseline_0113": MW_ADV_MARL_BASELINE_0113,
    # MultiWalker (0114)
    "mw_split_outage_curriculum_happo_0114": MW_SPLIT_OUTAGE_CURRICULUM_HAPPO_0114,
    # MultiWalker (0116)
    "mw_happo_fall_0": MW_HAPPO_FALL_0,
    # MultiWalker (0121)
    "mw_no_outage_phase_0121": MW_NO_OUTAGE_PHASE_0121,
    # w/o disturb
    "fixed_hyper_normal_obs_normal_reward": FIXED_HYPER_NORMAL_OBS_NORMAL_REWARD,
    # w/o phase
    "fixed_hyper_ext_obs_normal_reward": FIXED_HYPER_EXT_OBS_NORMAL_REWARD,
    # Variant (n=2~9)
    "mw_variable_n_curriculum_0116_n2": MW_VARIABLE_N_CURRICULUM_0116_N2,
    "mw_variable_n_curriculum_0116_n5": MW_VARIABLE_N_CURRICULUM_0116_N5,
    "mw_variable_n_curriculum_0116_n6": MW_VARIABLE_N_CURRICULUM_0116_N6,
    "mw_variable_n_curriculum_0116_n7": MW_VARIABLE_N_CURRICULUM_0116_N7,
    "mw_variable_n_curriculum_0116_n8": MW_VARIABLE_N_CURRICULUM_0116_N8,
    "mw_variable_n_curriculum_0116_n9": MW_VARIABLE_N_CURRICULUM_0116_N9,
    "mw_mappo_0119_scale_n2_baseline": MW_MAPPO_0119_SCALE_N2_BASELINE,
    "mw_mappo_0119_scale_n5_baseline": MW_MAPPO_0119_SCALE_N5_BASELINE,
    "mw_mappo_0119_scale_n6_baseline": MW_MAPPO_0119_SCALE_N6_BASELINE,
    "mw_mappo_0119_scale_n7_baseline": MW_MAPPO_0119_SCALE_N7_BASELINE,
    "mw_mappo_0119_scale_n8_baseline": MW_MAPPO_0119_SCALE_N8_BASELINE,
    "mw_mappo_0119_scale_n9_baseline": MW_MAPPO_0119_SCALE_N9_BASELINE,
    # ────────────────────────────────────────────────────────────────
    # MAPDN
    # ────────────────────────────────────────────────────────────────
    "mapdn_baseline_raw": MAPDN_BASELINE_RAW,
    "mapdn_baseline_raw_happo": MAPDN_BASELINE_RAW_HAPPO,
    "mapdn_baseline_raw_hasac": MAPDN_BASELINE_RAW_HASAC,
    "mapdn_phase_reward": MAPDN_PHASE_REWARD,
    # MAPDN Transient 1M 系列 (0113)
    "mapdn_transient_1m_mappo_baseline": MAPDN_TRANSIENT_1M_MAPPO_BASELINE,
    "mapdn_transient_1m_happo_baseline": MAPDN_TRANSIENT_1M_HAPPO_BASELINE,
    "mapdn_transient_1m_adv_marl_baseline": MAPDN_TRANSIENT_1M_ADV_MARL_BASELINE,
    "mapdn_transient_1m_phase": MAPDN_TRANSIENT_1M_PHASE,
    # MAPDN Transient 1M 系列 (0114)
    "mapdn_tran_1m_0114_mappo": MAPDN_TRAN_1M_0114_MAPPO,
    "mapdn_tran_1m_0114_happo": MAPDN_TRAN_1M_0114_HAPPO,
    "mapdn_tran_1m_0114_hasac": MAPDN_TRAN_1M_0114_HASAC,
    "mapdn_tran_1m_0114_adv_marl": MAPDN_TRAN_1M_0114_ADV_MARL,
    "mapdn_tran_1m_0114_maddpg": MAPDN_TRAN_1M_0114_MADDPG,
    "mapdn_tran_1m_0114_phase": MAPDN_TRAN_1M_0114_PHASE,
    # MAPDN Curriculum 系列 (0114/1304)
    "mapdn_curriculum_0114_mappo": MAPDN_CURRICULUM_0114_MAPPO,
    "mapdn_curriculum_0114_happo": MAPDN_CURRICULUM_0114_HAPPO,
    "mapdn_curriculum_0114_hasac": MAPDN_CURRICULUM_0114_HASAC,
    "mapdn_curriculum_0114_adv_marl": MAPDN_CURRICULUM_0114_ADV_MARL,
    "mapdn_curriculum_0114_stab": MAPDN_CURRICULUM_0114_STAB,
    "mapdn_curriculum_0114_maddpg": MAPDN_CURRICULUM_0114_MADDPG,
    # MAPDN Curriculum 系列 (0115/1808)
    "mapdn_curriculum_0115_mappo": MAPDN_CURRICULUM_0115_MAPPO,
    "mapdn_curriculum_0115_happo": MAPDN_CURRICULUM_0115_HAPPO,
    "mapdn_curriculum_0115_hasac": MAPDN_CURRICULUM_0115_HASAC,
    "mapdn_curriculum_0115_adv_marl": MAPDN_CURRICULUM_0115_ADV_MARL,
    "mapdn_curriculum_0115_stab": MAPDN_CURRICULUM_0115_STAB,
    "mapdn_curriculum_0115_maddpg": MAPDN_CURRICULUM_0115_MADDPG,
    # MAPDN Transient Curriculum 系列 (0118/2031)
    "mapdn_curr_baseline_mappo_0118": MAPDN_CURR_BASELINE_MAPPO_0118,
    "mapdn_curr_baseline_happo_0118": MAPDN_CURR_BASELINE_HAPPO_0118,
    "mapdn_curr_baseline_hasac_0118": MAPDN_CURR_BASELINE_HASAC_0118,
    "mapdn_curr_baseline_adv_marl_0118": MAPDN_CURR_BASELINE_ADV_MARL_0118,
    "mapdn_curr_phase_0118": MAPDN_CURR_PHASE_0118,
    # Variant (141 / 322)
    "mapdn_multi_scale_case141_0119": MAPDN_MULTI_SCALE_CASE141_0119,
    "mapdn_multi_scale_case141_baseline_0119": MAPDN_MULTI_SCALE_CASE141_BASELINE_0119,
    "mapdn_multi_scale_case322_0119": MAPDN_MULTI_SCALE_CASE322_0119,
    "mapdn_multi_scale_case322_baseline_0119": MAPDN_MULTI_SCALE_CASE322_BASELINE_0119,
    # ────────────────────────────────────────────────────────────────
    # SUMO
    # ────────────────────────────────────────────────────────────────
    "sumo_baseline_raw": SUMO_BASELINE_RAW,
    "sumo_baseline_raw_happo": SUMO_BASELINE_RAW_HAPPO,
    "sumo_baseline_raw_hasac": SUMO_BASELINE_RAW_HASAC,
    # SUMO Curriculum 系列 (0115/2213)
    "sumo_curriculum_0115_hasac": SUMO_CURRICULUM_0115_HASAC,
    # SUMO Curriculum 系列 (0116/1518)
    "sumo_curriculum_0116_mappo": SUMO_CURRICULUM_0116_MAPPO,
    "sumo_curriculum_0116_happo": SUMO_CURRICULUM_0116_HAPPO,
    "sumo_curriculum_0116_adv_marl": SUMO_CURRICULUM_0116_ADV_MARL,
    "sumo_curriculum_0116_phase_reward": SUMO_CURRICULUM_0116_PHASE_REWARD,
    "sumo_phase_0116_sweep_best": SUMO_PHASE_0116_SWEEP_BEST,
    # Ablation (wo_disturb)
    "mw_ablation_phase_reward_wo_disturb_obs_0114": MW_ABLATION_PHASE_REWARD_WO_DISTURB_OBS_0114,
    "sumo_curriculum_ablation_0116_wo_disturb": SUMO_CURRICULUM_ABLATION_0116_WO_DISTURB,
    # Ablation (wo_phase)
    "sumo_curriculum_ablation_0116_wo_phase": SUMO_CURRICULUM_ABLATION_0116_WO_PHASE,
    "mapdn_curriculum_ablation_0116_wo_phase": MAPDN_CURRICULUM_ABLATION_0116_WO_PHASE,
    # Ablation (other)
    "mapdn_curriculum_ablation_0116_wo_transient_obs": MAPDN_CURRICULUM_ABLATION_0116_WO_TRANSIENT_OBS,
    # Variant (2x2 / 3x3)
    "sumo_variant_2x2": SUMO_VARIANT_2X2_0119,
    "sumo_variant_2x2_baseline": SUMO_VARIANT_2X2_BASELINE_0119,
    "sumo_variant_3x3": SUMO_VARIANT_3X3_0119,
    "sumo_variant_3x3_baseline": SUMO_VARIANT_3X3_BASELINE_0119,
}


# ════════════════════════════════════════════════════════════════
# ANCHOR Environment → Algorithm checkpoint table (强类型)
# ════════════════════════════════════════════════════════════════


@dataclass(slots=True)
class EnvAlgoCheckpoints:
    """
    一个环境对应一组算法 checkpoint。

    - 每个字段是一个 list：允许同一算法对应多个 checkpoint，方便横向比较。
    - 空 list 表示尚未收集/整理该算法在该环境上的 checkpoint。
    """

    mappo: list[TrainedCheckpointSpec]
    happo: list[TrainedCheckpointSpec]
    hasac: list[TrainedCheckpointSpec]
    adv_marl: list[TrainedCheckpointSpec]
    stab: list[TrainedCheckpointSpec]


@dataclass(slots=True)
class AblationCheckpoints:
    """
    Ablation checkpoints（用于控制变量对比）。

    - baseline_obs+baseline_reward
    - ext_obs+baseline_reward
    - baseline_obs+ext_reward
    """

    baseline_obs_baseline_reward: list[TrainedCheckpointSpec]
    ext_obs_baseline_reward: list[TrainedCheckpointSpec]
    baseline_obs_ext_reward: list[TrainedCheckpointSpec]


@dataclass(slots=True)
class MultiwalkerCheckpoints:
    algos: EnvAlgoCheckpoints
    ablations: AblationCheckpoints


@dataclass(slots=True)
class MapdnCheckpoints:
    algos: EnvAlgoCheckpoints
    ablations: AblationCheckpoints


@dataclass(slots=True)
class SumoCheckpoints:
    algos: EnvAlgoCheckpoints
    ablations: AblationCheckpoints


@dataclass(slots=True)
class OvercookedCheckpoints:
    algos: EnvAlgoCheckpoints
    ablations: AblationCheckpoints


# 全局导出：环境 → 该环境下的五算法 checkpoint
ENV_CHECKPOINTS = {
    "multiwalker": MultiwalkerCheckpoints(
        algos=EnvAlgoCheckpoints(
            mappo=[MW_OLD_SWEEP_BEST],
            happo=[MW_OLD_HAPPO_BEST],
            hasac=[MW_OLD_HASAC_BEST],
            adv_marl=[MW_ADV_MARL],
            stab=[TRANSIENT_REWARD_BEST],
        ),
        ablations=AblationCheckpoints(
            baseline_obs_baseline_reward=[FIXED_HYPER_NORMAL_OBS_NORMAL_REWARD],
            ext_obs_baseline_reward=[FIXED_HYPER_EXT_OBS_NORMAL_REWARD],
            baseline_obs_ext_reward=[],
        ),
    ),
    "mapdn": MapdnCheckpoints(
        algos=EnvAlgoCheckpoints(
            mappo=[MAPDN_BASELINE_RAW],
            happo=[MAPDN_BASELINE_RAW_HAPPO],
            hasac=[MAPDN_BASELINE_RAW_HASAC],
            adv_marl=[],
            stab=[],
        ),
        ablations=AblationCheckpoints(
            baseline_obs_baseline_reward=[],
            ext_obs_baseline_reward=[
                MAPDN_CURRICULUM_ABLATION_0116_WO_PHASE,  # 有 transient obs，无 phase reward
            ],
            baseline_obs_ext_reward=[
                MAPDN_CURRICULUM_ABLATION_0116_WO_TRANSIENT_OBS,  # 无 transient obs，有 phase reward
            ],
        ),
    ),
    "sumo": SumoCheckpoints(
        algos=EnvAlgoCheckpoints(
            mappo=[
                SUMO_BASELINE_RAW,
                SUMO_CURRICULUM_0116_MAPPO,
                SUMO_CURRICULUM_0116_PHASE_REWARD,
                SUMO_PHASE_0116_SWEEP_BEST,
            ],
            happo=[
                SUMO_BASELINE_RAW_HAPPO,
                SUMO_CURRICULUM_0116_HAPPO,
            ],
            hasac=[SUMO_BASELINE_RAW_HASAC, SUMO_CURRICULUM_0115_HASAC],
            adv_marl=[
                SUMO_CURRICULUM_0116_ADV_MARL,
            ],
            stab=[],
        ),
        ablations=AblationCheckpoints(
            baseline_obs_baseline_reward=[
                SUMO_CURRICULUM_0116_MAPPO,  # Baseline: 禁用 extended_obs 和 phase reward
            ],
            ext_obs_baseline_reward=[
                SUMO_CURRICULUM_ABLATION_0116_WO_PHASE,  # 有 disturb obs，无 phase reward
            ],
            baseline_obs_ext_reward=[
                SUMO_CURRICULUM_ABLATION_0116_WO_DISTURB,  # 无 disturb obs，有 phase reward
            ],
        ),
    ),
    "overcooked": OvercookedCheckpoints(
        algos=EnvAlgoCheckpoints(
            mappo=[],
            happo=[],
            hasac=[],
            adv_marl=[],
            stab=[],
        ),
        ablations=AblationCheckpoints(
            baseline_obs_baseline_reward=[],
            ext_obs_baseline_reward=[],
            baseline_obs_ext_reward=[],
        ),
    ),
}


# ════════════════════════════════════════════════════════════════
# 交互式入口：直接运行此文件时启动交互模式
# ════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    selector = InteractiveSelector(
        all_checkpoints=ALL_CHECKPOINTS,
        task_base_dir="sources/new_arch/eval_runs/logs",
    )
    selector.run_interactive()
