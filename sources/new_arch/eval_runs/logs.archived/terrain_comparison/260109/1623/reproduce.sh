#!/bin/bash
# 复现评估任务: terrain_comparison
# CSV 结果: sources/new_arch/eval_runs/logs/terrain_comparison/260109/1623/summary_260109_1625.csv
#
# 执行所有评估命令:

uv run -m sources.new_arch.runs.260107.transient_continuous_phase2.config mode=EVAL checkpoint.path="/root/proj/2507-multiwalker-harl/sources/new_arch/results/260105/0754/15-029-pettingzoo_mw/train/result/models" eval_env_cfg.baseline_compatible_obs=True eval_algo_cfg.eval.eval_episodes=100 eval_algo_cfg.eval.n_eval_rollout_threads=10 +run_group.manual_path="eval_runs/terrain_comparison/baseline_normal"

uv run -m sources.new_arch.runs.260107.transient_continuous_phase2.config mode=EVAL checkpoint.path="/root/proj/2507-multiwalker-harl/sources/new_arch/results/260107/1209/58-521-pettingzoo_mw/train/result/models" eval_algo_cfg.eval.eval_episodes=100 eval_algo_cfg.eval.n_eval_rollout_threads=10 +run_group.manual_path="eval_runs/terrain_comparison/phase2_20m"

uv run -m sources.new_arch.runs.260107.transient_continuous_phase2.config mode=EVAL checkpoint.path="/root/proj/2507-multiwalker-harl/sources/new_arch/results/260104/1839/10-536-pettingzoo_mw/train/result/models" eval_algo_cfg.eval.eval_episodes=100 eval_algo_cfg.eval.n_eval_rollout_threads=10 +run_group.manual_path="eval_runs/terrain_comparison/transient_reward_best"

uv run -m sources.new_arch.runs.260107.transient_continuous_phase2.config mode=EVAL checkpoint.path="/root/proj/2507-multiwalker-harl/sources/new_arch/results/260106/1042/41-951-pettingzoo_mw/train/result/models" eval_algo_cfg.eval.eval_episodes=100 eval_algo_cfg.eval.n_eval_rollout_threads=10 +run_group.manual_path="eval_runs/terrain_comparison/ab(no env; +obs, rew)"

uv run -m sources.new_arch.runs.260107.transient_continuous_phase2.config mode=EVAL checkpoint.path="/root/proj/2507-multiwalker-harl/sources/new_arch/results/260105/1941/41-444-pettingzoo_mw/train/result/models" eval_env_cfg.baseline_compatible_obs=True eval_algo_cfg.eval.eval_episodes=100 eval_algo_cfg.eval.n_eval_rollout_threads=10 +run_group.manual_path="eval_runs/terrain_comparison/fixed_hyper_normal_obs_normal_reward"

uv run -m sources.new_arch.runs.260107.transient_continuous_phase2.config mode=EVAL checkpoint.path="/root/proj/2507-multiwalker-harl/sources/new_arch/results/260105/1941/41-543-pettingzoo_mw/train/result/models" eval_algo_cfg.eval.eval_episodes=100 eval_algo_cfg.eval.n_eval_rollout_threads=10 +run_group.manual_path="eval_runs/terrain_comparison/fixed_hyper_ext_obs_normal_reward"

uv run -m sources.new_arch.runs.260107.transient_continuous_phase2.config mode=EVAL checkpoint.path="/root/proj/2507-multiwalker-harl/sources/new_arch/results/260105/1941/41-504-pettingzoo_mw/train/result/models" eval_algo_cfg.eval.eval_episodes=100 eval_algo_cfg.eval.n_eval_rollout_threads=10 +run_group.manual_path="eval_runs/terrain_comparison/fixed_hyper_ext_obs_phase_reward"

