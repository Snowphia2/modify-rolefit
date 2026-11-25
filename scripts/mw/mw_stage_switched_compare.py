#!/usr/bin/env python
"""MultiWalker 四阶段故障场景下 balanced vs stage-switched 对比评测。"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.mw.mw_stage_switched_rollout import (
    PolicyBundle,
    build_env_args,
    build_policy_bundle,
    create_primary_runner,
    load_checkpoint_config,
    resolve_checkpoint_dir,
    select_policy_name,
)
from mmarl.framework.core.runtime.plugins.core.path_manager.path_manager import (
    PathManager,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_BASE = REPO_ROOT / 'sources/new_arch/results'
BALANCED_CHECKPOINT = (
    REPO_ROOT
    / 'sources/new_arch/results/260706/1734/33-644-pettingzoo_mw/train/result/models'
)
REDISTRIBUTION_CHECKPOINT = (
    REPO_ROOT
    / 'sources/new_arch/results/260702/1944/49-166-pettingzoo_mw/train/result/models'
)
STABILIZATION_CHECKPOINT = (
    REPO_ROOT
    / 'sources/new_arch/results/260704/1808/28-166-pettingzoo_mw/train/result/models'
)

SURVIVAL_HORIZONS = (500, 600, 700, 800)
ANGLE_STABLE_THRESHOLD_DEG = 5.0


@dataclass
class EpisodeResult:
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
    angle_below_5deg_steps_500: int = 0
    angle_below_5deg_steps_600: int = 0
    angle_below_5deg_steps_700: int = 0
    angle_below_5deg_steps_800: int = 0


@dataclass
class MethodSummary:
    method: str
    episodes: int
    ltsr_rate: float
    sr_rate: float
    mean_reward: float
    mean_steps: float
    mean_package_dx: float
    mean_max_abs_package_angle_deg: float
    survival_at_500: float
    survival_at_600: float
    survival_at_700: float
    survival_at_800: float
    angle_stable_ratio_at_500_5deg: float
    angle_stable_ratio_at_600_5deg: float
    angle_stable_ratio_at_700_5deg: float
    angle_stable_ratio_at_800_5deg: float




def _count_angle_stable_steps(
    counts: dict[int, int],
    *,
    step_count: int,
    angle_deg: float,
) -> None:
    if angle_deg >= ANGLE_STABLE_THRESHOLD_DEG:
        return
    for horizon in SURVIVAL_HORIZONS:
        if step_count <= horizon:
            counts[horizon] += 1


def _angle_stable_ratio(results: Sequence[EpisodeResult], horizon: int) -> float:
    if not results:
        return 0.0
    field = f'angle_below_5deg_steps_{horizon}'
    return mean(getattr(r, field) / horizon for r in results)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='四阶段故障场景下 balanced 与 stage-switched 的对比评测'
    )
    parser.add_argument('--episodes', type=int, default=20, help='评测 episode 数')
    parser.add_argument('--seed', type=int, default=1, help='基础随机种子')
    parser.add_argument('--algo', default='mappo', help='算法名')
    parser.add_argument(
        '--balanced-checkpoint',
        type=Path,
        default=BALANCED_CHECKPOINT,
        help='balanced checkpoint（models 目录或其父目录）',
    )
    parser.add_argument(
        '--redistribution-checkpoint',
        type=Path,
        default=REDISTRIBUTION_CHECKPOINT,
        help='单故障 checkpoint（models 目录或其父目录）',
    )
    parser.add_argument(
        '--stabilization-checkpoint',
        type=Path,
        default=STABILIZATION_CHECKPOINT,
        help='双故障 checkpoint（models 目录或其父目录）',
    )
    parser.add_argument(
        '--pair',
        type=str,
        default='random',
        help='故障 pair，默认 random；也可指定为 1,2 这种固定 pair',
    )
    parser.add_argument('--max-cycles', type=int, default=1000, help='单回合最大步数')
    parser.add_argument('--primary-start', type=int, default=250)
    parser.add_argument('--primary-end', type=int, default=800)
    parser.add_argument('--secondary-start', type=int, default=500)
    parser.add_argument('--secondary-end', type=int, default=700)
    parser.add_argument('--primary-reduction', type=float, default=0.2)
    parser.add_argument('--secondary-reduction', type=float, default=0.4)
    parser.add_argument('--terrain-roughness', type=float, default=1.5)
    parser.add_argument(
        '--angle-threshold-deg',
        type=float,
        default=5.0,
        help='SR 的 payload 倾角阈值（度）',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=None,
        help='输出目录；不传则自动生成到 sources/new_arch/results/.../compare/result/',
    )
    return parser.parse_args()


def resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        return args.output_dir
    run_group = PathManager.generate_run_group('pettingzoo_mw')
    return DEFAULT_RESULTS_BASE / run_group / 'compare' / 'result'


def init_policies(
    runner: Any,
    args: argparse.Namespace,
    single_cfg: dict[str, Any],
    double_cfg: dict[str, Any],
    single_dir: Path,
    double_dir: Path,
) -> dict[str, PolicyBundle]:
    return {
        'balanced': PolicyBundle(
            name='balanced',
            actor=runner.actor,
            recurrent_n=runner.recurrent_n,
            rnn_hidden_size=runner.rnn_hidden_size,
        ),
        'redistribution': build_policy_bundle(
            name='redistribution',
            algo=args.algo,
            models_dir=single_dir,
            raw_cfg=single_cfg,
            obs_spaces=runner.envs.observation_space,
            act_spaces=runner.envs.action_space,
            num_agents=runner.num_agents,
            device=runner.device,
        ),
        'stabilization': build_policy_bundle(
            name='stabilization',
            algo=args.algo,
            models_dir=double_dir,
            raw_cfg=double_cfg,
            obs_spaces=runner.envs.observation_space,
            act_spaces=runner.envs.action_space,
            num_agents=runner.num_agents,
            device=runner.device,
        ),
    }


def get_active_pair(env: Any) -> str:
    playbooks = getattr(env, '_playbooks', [])
    if not playbooks:
        return 'unknown'
    schedule = getattr(playbooks[0], '_active_schedule', [])
    if not schedule:
        return 'unknown'
    walkers = [str(entry.walker_idx) for entry in schedule]
    return ','.join(walkers)


def pick_policy_name(method: str, step_idx: int, args: argparse.Namespace) -> str:
    if method == 'balanced':
        return 'balanced'
    return select_policy_name(step_idx, args)


def active_fault_agents(runner: Any, step_idx: int) -> set[int]:
    """根据当前 episode 的真实 schedule 返回活动故障 agent。"""
    playbooks = getattr(runner.envs, '_playbooks', [])
    schedule = getattr(playbooks[0], '_active_schedule', []) if playbooks else []
    return {
        int(entry.walker_idx)
        for entry in schedule
        if entry.trigger_step <= step_idx < entry.restore_step
    }


def step_with_policies(
    runner: Any,
    policies: dict[str, PolicyBundle],
    runtime: dict[str, dict[str, np.ndarray]],
    obs: np.ndarray,
    available_actions: np.ndarray | None,
    method: str,
    step_idx: int,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray | None, float, bool]:
    actions_collector = []
    for agent_id in range(runner.num_agents):
        if method == 'agent_level_stage_switched':
            affected = active_fault_agents(runner, step_idx)
            if agent_id not in affected:
                policy_name = 'balanced'
            elif len(affected) == 1:
                policy_name = 'redistribution'
            else:
                policy_name = 'stabilization'
        else:
            policy_name = pick_policy_name(method, step_idx, args)
        bundle = policies[policy_name]
        bundle_runtime = runtime[policy_name]
        rnn_states = bundle_runtime['rnn_states']
        masks = bundle_runtime['masks']
        action, next_rnn_state = bundle.actor[agent_id].act(
            obs[:, agent_id],
            rnn_states[:, agent_id],
            masks[:, agent_id],
            available_actions[:, agent_id]
            if available_actions is not None and available_actions[0] is not None
            else None,
            deterministic=True,
        )
        rnn_states[:, agent_id] = next_rnn_state.detach().cpu().numpy()
        actions_collector.append(action.detach().cpu().numpy())

    actions = np.array(actions_collector).transpose(1, 0, 2)

    if runner.manual_expand_dims:
        next_obs, _, rewards, dones, _, next_available_actions = runner.envs.step(actions[0])
        reward_value = float(np.asarray(rewards[0][0]).reshape(-1)[0])
        done = bool(dones[0])
        next_obs = np.expand_dims(np.array(next_obs), axis=0)
        if next_available_actions is not None:
            next_available_actions = np.expand_dims(
                np.array(next_available_actions),
                axis=0,
            )
    else:
        next_obs, _, rewards, dones, _, next_available_actions = runner.envs.step(actions)
        reward_value = float(np.asarray(rewards[0][0][0]).reshape(-1)[0])
        done = bool(dones[0][0])

    return next_obs, next_available_actions, reward_value, done


def evaluate_method(
    method: str,
    args: argparse.Namespace,
    baseline_cfg: dict[str, Any],
    single_cfg: dict[str, Any],
    double_cfg: dict[str, Any],
    baseline_dir: Path,
    single_dir: Path,
    double_dir: Path,
) -> list[EpisodeResult]:
    env_args = build_env_args(args)
    runner = create_primary_runner(args, baseline_cfg['algo_args'], env_args, baseline_dir)
    results: list[EpisodeResult] = []

    try:
        policies = init_policies(runner, args, single_cfg, double_cfg, single_dir, double_dir)

        for episode_idx in range(args.episodes):
            obs, _, available_actions = runner.envs.reset()
            if runner.manual_expand_dims:
                obs = np.expand_dims(np.array(obs), axis=0)
                if available_actions is not None:
                    available_actions = np.expand_dims(
                        np.array(available_actions),
                        axis=0,
                    )

            runtime = {
                name: {
                    'rnn_states': reset_runtime[0],
                    'masks': reset_runtime[1],
                }
                for name, policy in policies.items()
                for reset_runtime in [policy.reset_runtime(runner.env_num, runner.num_agents)]
            }

            root_env = runner.envs.root_env
            pair = get_active_pair(runner.envs)
            package_x_start = float(root_env.package.position.x)
            episode_reward = 0.0
            steps_survived = 0
            max_abs_angle_deg = abs(float(np.rad2deg(root_env.package.angle)))
            fallen = bool(np.any(root_env.fallen_walkers))
            game_over = bool(root_env.game_over)
            angle_violation = max_abs_angle_deg >= args.angle_threshold_deg
            angle_below_threshold_counts = {horizon: 0 for horizon in SURVIVAL_HORIZONS}

            for step_idx in range(args.max_cycles):
                obs, available_actions, reward_value, done = step_with_policies(
                    runner,
                    policies,
                    runtime,
                    obs,
                    available_actions,
                    method,
                    step_idx,
                    args,
                )
                root_env = runner.envs.root_env
                steps_survived = step_idx + 1
                episode_reward += reward_value

                angle_deg = abs(float(np.rad2deg(root_env.package.angle)))
                _count_angle_stable_steps(
                    angle_below_threshold_counts,
                    step_count=steps_survived,
                    angle_deg=angle_deg,
                )
                max_abs_angle_deg = max(max_abs_angle_deg, angle_deg)
                angle_violation = angle_violation or angle_deg >= args.angle_threshold_deg
                fallen = fallen or bool(np.any(root_env.fallen_walkers))
                game_over = game_over or bool(root_env.game_over)

                if done:
                    break

            ltsr = int(steps_survived >= args.max_cycles)
            sr = int(ltsr == 1 and not angle_violation and not fallen and not game_over)
            package_dx = float(root_env.package.position.x) - package_x_start
            results.append(
                EpisodeResult(
                    method=method,
                    episode_idx=episode_idx,
                    seed=args.seed,
                    pair=pair,
                    steps_survived=steps_survived,
                    ltsr=ltsr,
                    sr=sr,
                    episode_reward=episode_reward,
                    package_dx=package_dx,
                    max_abs_package_angle_deg=max_abs_angle_deg,
                    angle_threshold_deg=args.angle_threshold_deg,
                    fallen=int(fallen),
                    game_over=int(game_over),
                    angle_below_5deg_steps_500=angle_below_threshold_counts[500],
                    angle_below_5deg_steps_600=angle_below_threshold_counts[600],
                    angle_below_5deg_steps_700=angle_below_threshold_counts[700],
                    angle_below_5deg_steps_800=angle_below_threshold_counts[800],
                )
            )
    finally:
        runner.close()

    return results


def summarize(method: str, results: list[EpisodeResult]) -> MethodSummary:
    return MethodSummary(
        method=method,
        episodes=len(results),
        ltsr_rate=mean(r.ltsr for r in results),
        sr_rate=mean(r.sr for r in results),
        mean_reward=mean(r.episode_reward for r in results),
        mean_steps=mean(r.steps_survived for r in results),
        mean_package_dx=mean(r.package_dx for r in results),
        mean_max_abs_package_angle_deg=mean(r.max_abs_package_angle_deg for r in results),
        survival_at_500=mean(int(r.steps_survived >= 500) for r in results),
        survival_at_600=mean(int(r.steps_survived >= 600) for r in results),
        survival_at_700=mean(int(r.steps_survived >= 700) for r in results),
        survival_at_800=mean(int(r.steps_survived >= 800) for r in results),
        angle_stable_ratio_at_500_5deg=_angle_stable_ratio(results, 500),
        angle_stable_ratio_at_600_5deg=_angle_stable_ratio(results, 600),
        angle_stable_ratio_at_700_5deg=_angle_stable_ratio(results, 700),
        angle_stable_ratio_at_800_5deg=_angle_stable_ratio(results, 800),
    )


def write_outputs(
    output_dir: Path,
    args: argparse.Namespace,
    baseline_results: list[EpisodeResult],
    stage_results: list[EpisodeResult],
    agent_stage_results: list[EpisodeResult],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_summary = asdict(summarize('balanced', baseline_results))
    stage_summary = asdict(summarize('stage_switched', stage_results))
    agent_stage_summary = asdict(
        summarize('agent_level_stage_switched', agent_stage_results)
    )
    delta_summary = {
        'ltsr_rate': stage_summary['ltsr_rate'] - baseline_summary['ltsr_rate'],
        'sr_rate': stage_summary['sr_rate'] - baseline_summary['sr_rate'],
        'mean_reward': stage_summary['mean_reward'] - baseline_summary['mean_reward'],
        'mean_steps': stage_summary['mean_steps'] - baseline_summary['mean_steps'],
        'mean_package_dx': stage_summary['mean_package_dx'] - baseline_summary['mean_package_dx'],
    }
    agent_delta_summary = {
        'ltsr_rate': agent_stage_summary['ltsr_rate'] - baseline_summary['ltsr_rate'],
        'sr_rate': agent_stage_summary['sr_rate'] - baseline_summary['sr_rate'],
        'mean_reward': agent_stage_summary['mean_reward'] - baseline_summary['mean_reward'],
        'mean_steps': agent_stage_summary['mean_steps'] - baseline_summary['mean_steps'],
        'mean_package_dx': agent_stage_summary['mean_package_dx'] - baseline_summary['mean_package_dx'],
    }
    summary: dict[str, Any] = {
        'config': {
            'episodes': args.episodes,
            'seed': args.seed,
            'pair': args.pair,
            'max_cycles': args.max_cycles,
            'primary_window': [args.primary_start, args.primary_end],
            'secondary_window': [args.secondary_start, args.secondary_end],
            'primary_reduction': args.primary_reduction,
            'secondary_reduction': args.secondary_reduction,
            'angle_threshold_deg': args.angle_threshold_deg,
            'balanced_checkpoint': str(resolve_checkpoint_dir(args.balanced_checkpoint)),
            'redistribution_checkpoint': str(resolve_checkpoint_dir(args.redistribution_checkpoint)),
            'stabilization_checkpoint': str(resolve_checkpoint_dir(args.stabilization_checkpoint)),
        },
        'metric_definition': {
            'ltsr': 'episode 跑满 max_cycles 记为 1，否则为 0',
            'sr': '在 LTSR=1 基础上，且全过程 payload |angle| < 阈值、无 fallen walker、无 game_over',
            'survival_at_x': 'episode 跑到至少 X 步的比例，当前输出 X=500/600/700/800',
            'angle_stable_ratio_at_x_5deg': '对所有 episode 统计；前 X 步里 payload |angle| < 5° 的步数占比。若 episode 未活到 X 步，则后续步按 0 计入，再对所有 episode 取平均',
        },
        'methods': {
            'balanced': baseline_summary,
            'stage_switched': stage_summary,
            'agent_level_stage_switched': agent_stage_summary,
        },
        'delta': delta_summary,
        'agent_level_delta': agent_delta_summary,
    }

    summary_path = output_dir / 'summary.json'
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

    csv_path = output_dir / 'episode_metrics.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(baseline_results[0]).keys()))
        writer.writeheader()
        for row in baseline_results + stage_results:
            writer.writerow(asdict(row))

    md_path = output_dir / 'summary.md'
    md_lines = [
        '# Stage-Switched Compare',
        '',
        f'- output_dir: `{output_dir}`',
        f'- episodes: `{args.episodes}`',
        f'- pair: `{args.pair}`',
        f'- angle_threshold_deg: `{args.angle_threshold_deg}`',
        '',
        '| method | LTSR | SR | S@500 | S@600 | S@700 | S@800 | A<5@500 | A<5@600 | A<5@700 | A<5@800 | mean reward | mean steps | mean package dx | mean max |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
        (
            f"| balanced | {baseline_summary['ltsr_rate']:.3f} | "
            f"{baseline_summary['sr_rate']:.3f} | "
            f"{baseline_summary['survival_at_500']:.3f} | "
            f"{baseline_summary['survival_at_600']:.3f} | "
            f"{baseline_summary['survival_at_700']:.3f} | "
            f"{baseline_summary['survival_at_800']:.3f} | "
            f"{baseline_summary['angle_stable_ratio_at_500_5deg']:.3f} | "
            f"{baseline_summary['angle_stable_ratio_at_600_5deg']:.3f} | "
            f"{baseline_summary['angle_stable_ratio_at_700_5deg']:.3f} | "
            f"{baseline_summary['angle_stable_ratio_at_800_5deg']:.3f} | "
            f"{baseline_summary['mean_reward']:.3f} | "
            f"{baseline_summary['mean_steps']:.1f} | "
            f"{baseline_summary['mean_package_dx']:.3f} | "
            f"{baseline_summary['mean_max_abs_package_angle_deg']:.3f} |"
        ),
        (
            f"| stage_switched | {stage_summary['ltsr_rate']:.3f} | "
            f"{stage_summary['sr_rate']:.3f} | "
            f"{stage_summary['survival_at_500']:.3f} | "
            f"{stage_summary['survival_at_600']:.3f} | "
            f"{stage_summary['survival_at_700']:.3f} | "
            f"{stage_summary['survival_at_800']:.3f} | "
            f"{stage_summary['angle_stable_ratio_at_500_5deg']:.3f} | "
            f"{stage_summary['angle_stable_ratio_at_600_5deg']:.3f} | "
            f"{stage_summary['angle_stable_ratio_at_700_5deg']:.3f} | "
            f"{stage_summary['angle_stable_ratio_at_800_5deg']:.3f} | "
            f"{stage_summary['mean_reward']:.3f} | "
            f"{stage_summary['mean_steps']:.1f} | "
            f"{stage_summary['mean_package_dx']:.3f} | "
            f"{stage_summary['mean_max_abs_package_angle_deg']:.3f} |"
        ),
        (
            f"| agent_level_stage_switched | {agent_stage_summary['ltsr_rate']:.3f} | "
            f"{agent_stage_summary['sr_rate']:.3f} | "
            f"{agent_stage_summary['survival_at_500']:.3f} | "
            f"{agent_stage_summary['survival_at_600']:.3f} | "
            f"{agent_stage_summary['survival_at_700']:.3f} | "
            f"{agent_stage_summary['survival_at_800']:.3f} | "
            f"{agent_stage_summary['angle_stable_ratio_at_500_5deg']:.3f} | "
            f"{agent_stage_summary['angle_stable_ratio_at_600_5deg']:.3f} | "
            f"{agent_stage_summary['angle_stable_ratio_at_700_5deg']:.3f} | "
            f"{agent_stage_summary['angle_stable_ratio_at_800_5deg']:.3f} | "
            f"{agent_stage_summary['mean_reward']:.3f} | "
            f"{agent_stage_summary['mean_steps']:.1f} | "
            f"{agent_stage_summary['mean_package_dx']:.3f} | "
            f"{agent_stage_summary['mean_max_abs_package_angle_deg']:.3f} |"
        ),
        '',
        f"- delta SR: `{delta_summary['sr_rate']:.3f}`",
        f"- delta LTSR: `{delta_summary['ltsr_rate']:.3f}`",
        f"- delta reward: `{delta_summary['mean_reward']:.3f}`",
        f"- agent-level delta SR: `{agent_delta_summary['sr_rate']:.3f}`",
        f"- agent-level delta LTSR: `{agent_delta_summary['ltsr_rate']:.3f}`",
        f"- agent-level delta reward: `{agent_delta_summary['mean_reward']:.3f}`",
    ]
    md_path.write_text('\n'.join(md_lines), encoding='utf-8')

    print(f'compare outputs: {output_dir}')
    print(f'  - {summary_path}')
    print(f'  - {csv_path}')
    print(f'  - {md_path}')


def main() -> None:
    args = parse_args()
    output_dir = resolve_output_dir(args)
    baseline_dir = resolve_checkpoint_dir(args.balanced_checkpoint)
    single_dir = resolve_checkpoint_dir(args.redistribution_checkpoint)
    double_dir = resolve_checkpoint_dir(args.stabilization_checkpoint)
    baseline_cfg = load_checkpoint_config(baseline_dir)
    single_cfg = load_checkpoint_config(single_dir)
    double_cfg = load_checkpoint_config(double_dir)

    baseline_results = evaluate_method(
        'balanced',
        args,
        baseline_cfg,
        single_cfg,
        double_cfg,
        baseline_dir,
        single_dir,
        double_dir,
    )
    stage_results = evaluate_method(
        'stage_switched',
        args,
        baseline_cfg,
        single_cfg,
        double_cfg,
        baseline_dir,
        single_dir,
        double_dir,
    )
    agent_stage_results = evaluate_method(
        'agent_level_stage_switched',
        args,
        baseline_cfg,
        single_cfg,
        double_cfg,
        baseline_dir,
        single_dir,
        double_dir,
    )
    write_outputs(
        output_dir,
        args,
        baseline_results,
        stage_results,
        agent_stage_results,
    )


if __name__ == '__main__':
    main()
