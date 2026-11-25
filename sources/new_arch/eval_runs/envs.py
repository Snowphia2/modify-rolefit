"""
环境配置定义

提供 EnvSpec 类的实例，用于描述不同的评估环境。
"""

from mmarl.framework.tools.checkpoint_eval import EnvSpec

# ════════════════════════════════════════════════════════════════
# MultiWalker 环境
# ════════════════════════════════════════════════════════════════

# 1. 基础 baseline 环境（gamma999）
BASELINE_ENV = EnvSpec(
    name="baseline_env",
    module_path="sources.new_arch.runs.251225.baseline_gamma999.config",
    default_overrides=["eval_env_cfg.baseline_compatible_obs=True"],
)

# 2. 扰动环境（disturb_env）
DISTURB_ENV = EnvSpec(
    name="disturb_env",
    module_path="sources.new_arch.runs.251225.disturb_env.config",
    default_overrides=["eval_env_cfg.baseline_compatible_obs=True"],
)

# 3. 暂态奖励基线环境
TRANSIENT_BASELINE_ENV = EnvSpec(
    name="transient_baseline_env",
    module_path="sources.new_arch.runs.260102.transient_baseline.config",
    default_overrides=["eval_env_cfg.baseline_compatible_obs=True"],
)

# 4. 暂态连续环境（无 curriculum）
TRANSIENT_CONTINUOUS_ENV = EnvSpec(
    name="transient_continuous_env",
    module_path="sources.new_arch.runs.260107.transient_continuous_phase2.config",
    default_overrides=[],
)

# 5. 暂态连续 curriculum 环境（Phase 2）
TRANSIENT_CONTINUOUS_PHASE2_ENV = EnvSpec(
    name="transient_continuous_phase2_env",
    module_path="sources.new_arch.runs.260107.transient_continuous_phase2.config",
    default_overrides=[],
)

# 6. 暂态奖励 ablation 环境
TRANSIENT_REWARD_ABLATION_ENV = EnvSpec(
    name="transient_reward_ablation_env",
    module_path="sources.new_arch.runs.260104.multiwalker_transient_reward.config",
    default_overrides=[],
)


# ════════════════════════════════════════════════════════════════
# Overcooked 环境
# ════════════════════════════════════════════════════════════════

OVERCOOKED_BASELINE_ENV = EnvSpec(
    name="overcooked_baseline_env",
    module_path="sources.new_arch.runs.260102.overcooked_baseline.config",
    default_overrides=[],
)


# ════════════════════════════════════════════════════════════════
# 导出所有环境配置
# ════════════════════════════════════════════════════════════════

ALL_ENVS = {
    "baseline_env": BASELINE_ENV,
    "disturb_env": DISTURB_ENV,
    "transient_baseline_env": TRANSIENT_BASELINE_ENV,
    "transient_continuous_env": TRANSIENT_CONTINUOUS_ENV,
    "transient_continuous_phase2_env": TRANSIENT_CONTINUOUS_PHASE2_ENV,
    "transient_reward_ablation_env": TRANSIENT_REWARD_ABLATION_ENV,
    "overcooked_baseline_env": OVERCOOKED_BASELINE_ENV,
}
