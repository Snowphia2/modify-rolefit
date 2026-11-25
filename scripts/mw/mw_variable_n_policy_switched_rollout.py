#!/usr/bin/env python
"""Variable-N MultiWalker 的 balanced / curriculum 双策略切换 rollout。

两个 checkpoint 的观测接口不同：balanced 使用原始 31 维，curriculum
使用 ``35 + n_walkers`` 维暂态观测。本脚本只在推理边界做适配，不修改
现有环境、LLM 或旧的 n=3 stage-switch runner。
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
from statistics import mean
from typing import Any

import numpy as np
from gymnasium import spaces

from mmarl.framework.core import EnvId
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
from mmarl_custom.customized_envs.multiwalker_transient_continuous.overrides import (
    ContinuousOverrideConfig,
)
from mmarl_custom.customized_envs.multiwalker_transient_continuous.overrides.fixed_window_outage_playbook import (
    FixedWindowOutageEntry,
    FixedWindowOutageParams,
)
from mmarl_custom.customized_envs.multiwalker_transient_continuous_variable_n.exp_config import (
    VariableNEvalEnvConfig,
)
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import scripts.mw.mw_llm_stage_switched_rollout as llm_rollout
from scripts.mw.mw_llm_stage_switched_rollout import (
    build_llm_manager,
    build_stage_selector_with_manager,
    resolve_episode_video_paths,
    resolve_llm_trace_dir,
    resolve_stage_switch_log_path,
    rollout,
    setup_llm_env,
)
from scripts.mw.mw_stage_switched_rollout import (
    PolicyBundle,
    build_policy_bundle,
    create_primary_runner,
    load_checkpoint_config,
    resolve_checkpoint_dir,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_ROOT = REPO_ROOT / "mmarl_models"
RAW_OBS_DIM = 31
RAW_WALKER_DIM = 24
NEIGHBOR_AND_PACKAGE_DIM = 7
SURVIVAL_HORIZONS = (500, 600, 700, 800)
ANGLE_STABLE_THRESHOLD_DEG = 5.0


@dataclass
class EpisodeMetrics:
    method: str
    episode_idx: int
    seed: int
    pair: str
    steps_survived: int
    ltsr: int
    sr: int
    episode_reward: float
    package_dx: float
    max_abs_package_angle_deg: float
    angle_threshold_deg: float
    fallen: int
    game_over: int
    angle_below_5deg_steps_500: int
    angle_below_5deg_steps_600: int
    angle_below_5deg_steps_700: int
    angle_below_5deg_steps_800: int


class MetricsTrackingEnv:
    """透明代理：复用旧 rollout，同时统计 n=3 compare 的逐步指标。"""

    def __init__(self, env: Any, args: argparse.Namespace) -> None:
        self._env = env
        self._args = args
        self.results: list[EpisodeMetrics] = []
        self._episode_idx = -1

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        result = self._env.reset(*args, **kwargs)
        self._episode_idx += 1
        root_env = self._env.root_env
        self._start_x = float(root_env.package.position.x)
        self._reward = 0.0
        self._steps = 0
        self._max_angle = abs(float(np.rad2deg(root_env.package.angle)))
        self._angle_violation = self._max_angle >= self._args.angle_threshold_deg
        self._fallen = bool(np.any(root_env.fallen_walkers))
        self._game_over = bool(root_env.game_over)
        self._stable_counts = {horizon: 0 for horizon in SURVIVAL_HORIZONS}
        self._finalized = False
        return result

    def step(self, actions: Any) -> Any:
        result = self._env.step(actions)
        root_env = self._env.root_env
        self._steps += 1
        self._reward += float(np.asarray(result[2]).reshape(-1)[0])
        angle_deg = abs(float(np.rad2deg(root_env.package.angle)))
        self._max_angle = max(self._max_angle, angle_deg)
        self._angle_violation = (
            self._angle_violation or angle_deg >= self._args.angle_threshold_deg
        )
        self._fallen = self._fallen or bool(np.any(root_env.fallen_walkers))
        self._game_over = self._game_over or bool(root_env.game_over)
        if angle_deg < ANGLE_STABLE_THRESHOLD_DEG:
            for horizon in SURVIVAL_HORIZONS:
                if self._steps <= horizon:
                    self._stable_counts[horizon] += 1
        if bool(np.asarray(result[3]).reshape(-1)[0]):
            self._finalize(root_env)
        return result

    def finalize_open_episode(self) -> None:
        if self._episode_idx >= 0 and not self._finalized:
            self._finalize(self._env.root_env)

    def _finalize(self, root_env: Any) -> None:
        if self._finalized:
            return
        self._finalized = True
        ltsr = int(self._steps >= self._args.max_cycles)
        sr = int(
            ltsr
            and not self._angle_violation
            and not self._fallen
            and not self._game_over
        )
        counts = self._stable_counts
        self.results.append(
            EpisodeMetrics(
                method="llm_policy_switched",
                episode_idx=self._episode_idx,
                seed=self._args.seed,
                pair=self._args.pair,
                steps_survived=self._steps,
                ltsr=ltsr,
                sr=sr,
                episode_reward=self._reward,
                package_dx=float(root_env.package.position.x) - self._start_x,
                max_abs_package_angle_deg=self._max_angle,
                angle_threshold_deg=self._args.angle_threshold_deg,
                fallen=int(self._fallen),
                game_over=int(self._game_over),
                angle_below_5deg_steps_500=counts[500],
                angle_below_5deg_steps_600=counts[600],
                angle_below_5deg_steps_700=counts[700],
                angle_below_5deg_steps_800=counts[800],
            )
        )


def write_metrics(
    output_dir: Path, args: argparse.Namespace, results: list[EpisodeMetrics]
) -> None:
    if not results:
        return
    summary = {
        "method": "llm_policy_switched",
        "episodes": len(results),
        "ltsr_rate": mean(item.ltsr for item in results),
        "sr_rate": mean(item.sr for item in results),
        "mean_reward": mean(item.episode_reward for item in results),
        "mean_steps": mean(item.steps_survived for item in results),
        "mean_package_dx": mean(item.package_dx for item in results),
        "mean_max_abs_package_angle_deg": mean(
            item.max_abs_package_angle_deg for item in results
        ),
        **{
            f"survival_at_{h}": mean(int(item.steps_survived >= h) for item in results)
            for h in SURVIVAL_HORIZONS
        },
        **{
            f"angle_stable_ratio_at_{h}_5deg": mean(
                getattr(item, f"angle_below_5deg_steps_{h}") / h for item in results
            )
            for h in SURVIVAL_HORIZONS
        },
    }
    payload = {
        "config": vars(args),
        "metric_definition": {
            "ltsr": "跑满 max_cycles",
            "sr": "跑满且全程 |package.angle| < 阈值、无 fallen walker、无 game_over",
            "survival_at_x": "至少存活到 X 步",
            "angle_stable_ratio_at_x_5deg": "前 X 步 |package.angle| < 5° 的无条件步数比例，早停后的步数计 0",
        },
        "methods": {"llm_policy_switched": summary},
    }
    (output_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    with (output_dir / "episode_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(asdict(results[0])))
        writer.writeheader()
        writer.writerows(asdict(item) for item in results)
    headers = [
        "LTSR",
        "SR",
        "Survival-500",
        "Survival-600",
        "Survival-700",
        "Survival-800",
        "Angle<5deg-500",
        "Angle<5deg-600",
        "Angle<5deg-700",
        "Angle<5deg-800",
        "mean reward",
        "mean steps",
        "mean dx",
        "mean max angle",
    ]
    values = [
        f"{summary['ltsr_rate']:.3f}",
        f"{summary['sr_rate']:.3f}",
        *[f"{summary[f'survival_at_{h}']:.3f}" for h in SURVIVAL_HORIZONS],
        *[
            f"{summary[f'angle_stable_ratio_at_{h}_5deg']:.3f}"
            for h in SURVIVAL_HORIZONS
        ],
        f"{summary['mean_reward']:.3f}",
        f"{summary['mean_steps']:.1f}",
        f"{summary['mean_package_dx']:.3f}",
        f"{summary['mean_max_abs_package_angle_deg']:.3f}",
    ]
    markdown = [
        "# Variable-N LLM Policy Switch",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---:"] * len(headers)) + "|",
        "| " + " | ".join(values) + " |",
        "",
    ]
    (output_dir / "summary.md").write_text("\n".join(markdown), encoding="utf-8")


class ImmediateStageController(llm_rollout.StageController):
    """仅供 variable-N runner 使用：一次确认即立刻切换。"""

    def observe(self, target_stage: str, step_idx: int) -> tuple[str, bool]:
        if self.confirm_hits <= 1 and target_stage != self.current_stage:
            if step_idx - self.last_switch_step < self.min_hold_steps:
                return self.current_stage, False
            self.current_stage = target_stage
            self.last_switch_step = step_idx
            self.pending_stage = None
            self.pending_hits = 0
            return self.current_stage, True
        return super().observe(target_stage, step_idx)


class BaselineObservationAdapter:
    """把扩展观测还原为 balanced checkpoint 所需的原始 31 维观测。"""

    def __init__(self, actor: Any) -> None:
        self._actor = actor

    def act(self, obs: Any, *args: Any, **kwargs: Any) -> Any:
        raw_obs = np.concatenate(
            (
                np.asarray(obs)[..., :RAW_WALKER_DIM],
                np.asarray(obs)[..., -NEIGHBOR_AND_PACKAGE_DIM:],
            ),
            axis=-1,
        )
        return self._actor.act(raw_obs, *args, **kwargs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Variable-N MultiWalker: 双 LLM 选择 balanced / curriculum 策略"
    )
    parser.add_argument("--n-walkers", type=int, choices=(2, 5, 9), required=True)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-cycles", type=int, default=1000)
    parser.add_argument("--primary-start", type=int, default=250)
    parser.add_argument("--primary-end", type=int, default=800)
    parser.add_argument("--secondary-start", type=int, default=500)
    parser.add_argument("--secondary-end", type=int, default=700)
    parser.add_argument("--primary-reduction", type=float, default=0.2)
    parser.add_argument("--secondary-reduction", type=float, default=0.45)
    parser.add_argument("--terrain-roughness", type=float, default=1.0)
    parser.add_argument("--pair", default="random")
    parser.add_argument("--algo", default="mappo")
    parser.add_argument("--balanced-checkpoint", type=Path, default=None)
    parser.add_argument("--curriculum-checkpoint", type=Path, default=None)
    parser.add_argument("--llm-model", default="gpt-5.4")
    parser.add_argument("--llm-base-url", default="https://api.gpt.ge/v1")
    parser.add_argument("--stage-switch-llm-model", default=None)
    parser.add_argument("--stage-switch-llm-base-url", default=None)
    parser.add_argument("--llm-frequency", type=int, default=100)
    parser.add_argument("--llm-step-offset", type=int, default=20)
    parser.add_argument("--llm-trigger-mode", choices=("off", "hybrid"), default="off")
    parser.add_argument("--llm-trigger-angle-rad", type=float, default=0.1)
    parser.add_argument("--llm-trigger-detach-coverage", type=float, default=0.05)
    parser.add_argument("--llm-trigger-cooldown", type=int, default=20)
    parser.add_argument(
        "--stage-selector-mode", choices=("llm", "rule_by_problem_count"), default="llm"
    )
    parser.add_argument("--disable-stage-switch-llm", action="store_true")
    parser.add_argument("--stage-confirmations", type=int, default=0)
    parser.add_argument("--min-stage-hold-steps", type=int, default=0)
    parser.add_argument(
        "--initial-stage", choices=("balanced", "redistribution", "stabilization"), default="balanced"
    )
    parser.add_argument("--angle-threshold-deg", type=float, default=5.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-save-video", action="store_true")
    return parser.parse_args()


def checkpoint_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    n_walkers = args.n_walkers
    balanced = (
        args.balanced_checkpoint
        or MODEL_ROOT / f"mw_mappo_0119_scale_n{n_walkers}_baseline/models"
    )
    curriculum = (
        args.curriculum_checkpoint
        or MODEL_ROOT / f"mw_variable_n_curriculum_0116_n{n_walkers}/models"
    )
    return resolve_checkpoint_dir(balanced), resolve_checkpoint_dir(curriculum)


def parse_pair(pair: str, n_walkers: int) -> tuple[int, int] | None:
    if pair == "random":
        return None
    indices = tuple(int(part.strip()) for part in pair.split(","))
    if (
        len(indices) != 2
        or indices[0] == indices[1]
        or any(not 0 <= idx < n_walkers for idx in indices)
    ):
        raise ValueError(
            f"--pair 必须是 random 或两个不同的 [0,{n_walkers - 1}] walker，例如 0,1"
        )
    return indices


def build_schedule_candidates(
    args: argparse.Namespace,
) -> list[list[FixedWindowOutageEntry]]:
    fixed_pair = parse_pair(args.pair, args.n_walkers)
    pairs = (
        [fixed_pair]
        if fixed_pair
        else [
            (left, right)
            for left in range(args.n_walkers)
            for right in range(args.n_walkers)
            if left != right
        ]
    )
    return [
        [
            FixedWindowOutageEntry(
                left, args.primary_start, args.primary_end, args.primary_reduction
            ),
            FixedWindowOutageEntry(
                right,
                args.secondary_start,
                args.secondary_end,
                args.secondary_reduction,
            ),
        ]
        for left, right in pairs
    ]


def build_env_args(args: argparse.Namespace) -> dict[str, Any]:
    ContinuousOverrideConfig().configure()
    env_cfg = VariableNEvalEnvConfig(n_walkers=args.n_walkers)
    env_cfg.max_cycles = args.max_cycles
    env_cfg.terrain_length = 600
    env_cfg.scenario = "raw"
    env_cfg.terrain_roughness = args.terrain_roughness
    env_cfg.baseline_compatible_obs = False
    env_cfg.playbook_specs = [
        PlaybookSpec(
            name="variable_n_policy_switch_faults",
            impl_id="custom.continuous.fixed_outage",
            params=FixedWindowOutageParams(
                outage_schedule_candidates=build_schedule_candidates(args)
            ),
        )
    ]
    env_args = env_cfg.to_harl_env_args()
    env_args.update(
        _use_mmarl_env=True,
        _mmarl_env_id=EnvId.PETTINGZOO_MW,
        _mmarl_env_cfg=env_cfg,
        _mmarl_playbook_specs=env_cfg.playbook_specs,
        _mmarl_metric_cfgs=env_cfg.metric_cfgs,
        _mmarl_summary_specs=env_cfg.summary_specs,
    )
    return env_args


def build_policies(
    runner: Any, baseline_dir: Path, curriculum_dir: Path
) -> dict[str, PolicyBundle]:
    baseline_cfg = load_checkpoint_config(baseline_dir)
    curriculum_cfg = load_checkpoint_config(curriculum_dir)
    raw_spaces = [
        spaces.Box(low=-np.inf, high=np.inf, shape=(RAW_OBS_DIM,), dtype=np.float32)
        for _ in range(runner.num_agents)
    ]
    balanced = build_policy_bundle(
        "balanced",
        "mappo",
        baseline_dir,
        baseline_cfg,
        raw_spaces,
        runner.envs.action_space,
        runner.num_agents,
        runner.device,
    )
    balanced.actor = [BaselineObservationAdapter(actor) for actor in balanced.actor]
    curriculum = build_policy_bundle(
        "curriculum",
        "mappo",
        curriculum_dir,
        curriculum_cfg,
        runner.envs.observation_space,
        runner.envs.action_space,
        runner.num_agents,
        runner.device,
    )
    # 论文的三种 stage 对应到本实验仅有的两套模型：有问题即使用 curriculum。
    return {"balanced": balanced, "redistribution": curriculum, "stabilization": curriculum}


def main() -> None:
    args = parse_args()
    setup_llm_env(args.llm_model, args.llm_base_url)
    baseline_dir, curriculum_dir = checkpoint_paths(args)
    curriculum_cfg = load_checkpoint_config(curriculum_dir)
    env_args = build_env_args(args)
    episode_video_paths = resolve_episode_video_paths(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stage_log = resolve_stage_switch_log_path(args, episode_video_paths)
    trace_dir = resolve_llm_trace_dir(args, episode_video_paths)
    import os

    os.environ["STAGE_SWITCH_LLM_LOG_PATH"] = str(stage_log)
    os.environ["LLM_TRACE_DIR"] = str(trace_dir)
    runner = create_primary_runner(
        args, curriculum_cfg["algo_args"], env_args, curriculum_dir
    )
    try:
        metrics_env = MetricsTrackingEnv(runner.envs, args)
        runner.envs = metrics_env
        llm_manager = build_llm_manager(metrics_env)
        stage_selector = build_stage_selector_with_manager(args, llm_manager)
        setattr(llm_rollout, "StageController", ImmediateStageController)
        print(
            f"n_walkers={args.n_walkers}; balanced={baseline_dir}; curriculum={curriculum_dir}"
        )
        print(f"result_dir={args.output_dir}")
        rollout(
            runner,
            build_policies(runner, baseline_dir, curriculum_dir),
            llm_manager,
            stage_selector,
            args,
            episode_video_paths,
            trace_dir,
        )
        metrics_env.finalize_open_episode()
        write_metrics(args.output_dir, args, metrics_env.results)
    finally:
        runner.close()


if __name__ == "__main__":
    main()
