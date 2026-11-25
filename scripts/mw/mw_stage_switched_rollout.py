#!/usr/bin/env python
"""
MultiWalker 四阶段故障场景下的分阶段策略切换 rollout。

阶段定义（默认 1000 步）：
- 0 ~ 249: 正常，无故障，使用 balanced 策略
- 250 ~ 499: 单故障，使用 redistribution 策略
- 500 ~ 699: 双故障，使用 stabilization 策略
- 700 ~ 799: 单故障，使用 redistribution 策略
- 800 ~ 999: 正常恢复，使用 balanced 策略

环境侧复用 fixed_window_outage playbook；推理侧不改 runner，只在脚本里切换 actor。
默认会导出一个 mp4 到 outputs/mw_stage_switched_rollout/。

运行示例：
    uv run python scripts/mw/mw_stage_switched_rollout.py --episodes 5
    uv run python scripts/mw/mw_stage_switched_rollout.py --pair 1,2 --seed 7
"""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import imageio.v2 as imageio
import numpy as np
import torch
from harl.algorithms.actors import ALGO_REGISTRY
from harl.runners import RUNNER_REGISTRY
from harl.utils.trans_tools import _t2n

from mmarl.framework.core import EnvId
from mmarl.framework.core.runtime.plugins.core.path_manager.path_manager import (
    PathManager,
)
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
from mmarl_custom.customized_envs.multiwalker_transient_continuous.exp_config import (
    ContinuousEvalEnvConfig,
)
from mmarl_custom.customized_envs.multiwalker_transient_continuous.overrides import (
    ContinuousOverrideConfig,
)
from mmarl_custom.customized_envs.multiwalker_transient_continuous.overrides.fixed_window_outage_playbook import (
    FixedWindowOutageEntry,
    FixedWindowOutageParams,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BALANCED_CHECKPOINT = (
    REPO_ROOT / 'sources/new_arch/results/260706/1734/'
    '33-644-pettingzoo_mw/train/result/models'
)
REDISTRIBUTION_CHECKPOINT = (
    REPO_ROOT / 'sources/new_arch/results/260702/1944/'
    '49-166-pettingzoo_mw/train/result/models'
)
STABILIZATION_CHECKPOINT = (
    REPO_ROOT / 'sources/new_arch/results/260704/1808/'
    '28-166-pettingzoo_mw/train/result/models'
)
DEFAULT_RESULTS_BASE = REPO_ROOT / 'sources/new_arch/results'
VIDEO_FPS = 50


@dataclass
class PolicyBundle:
    """一套可独立维护 RNN 状态的策略。"""

    name: str
    actor: list[Any]
    recurrent_n: int
    rnn_hidden_size: int

    def reset_runtime(
        self, env_num: int, num_agents: int
    ) -> tuple[np.ndarray, np.ndarray]:
        rnn_states = np.zeros(
            (env_num, num_agents, self.recurrent_n, self.rnn_hidden_size),
            dtype=np.float32,
        )
        masks = np.ones((env_num, num_agents, 1), dtype=np.float32)
        return rnn_states, masks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='四阶段故障环境下的 MultiWalker 分阶段策略切换 rollout'
    )
    parser.add_argument('--episodes', type=int, default=5, help='渲染多少个 episode')
    parser.add_argument('--seed', type=int, default=1, help='环境种子')
    parser.add_argument(
        '--algo',
        default='mappo',
        help='算法名，应与 checkpoint 训练时一致',
    )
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
        help='故障 pair，格式如 1,2；默认 random 表示每个 episode 随机两人',
    )
    parser.add_argument('--max-cycles', type=int, default=1000, help='单回合最大步数')
    parser.add_argument(
        '--primary-start',
        type=int,
        default=250,
        help='主故障 walker 的开始步数',
    )
    parser.add_argument(
        '--primary-end',
        type=int,
        default=800,
        help='主故障 walker 的恢复步数',
    )
    parser.add_argument(
        '--secondary-start',
        type=int,
        default=500,
        help='次故障 walker 的开始步数',
    )
    parser.add_argument(
        '--secondary-end',
        type=int,
        default=700,
        help='次故障 walker 的恢复步数',
    )
    parser.add_argument(
        '--primary-reduction',
        type=float,
        default=0.2,
        help='主故障强度（动作降额比例）',
    )
    parser.add_argument(
        '--secondary-reduction',
        type=float,
        default=0.45,
        help='次故障强度（动作降额比例）',
    )
    parser.add_argument(
        '--video-path',
        type=Path,
        default=None,
        help='兼容参数：若 episodes=1 可直接指定单个 mp4；episodes>1 时会转成目录分集输出',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=None,
        help='输出目录；不传则自动生成到 sources/new_arch/results/YYMMDD/.../render/',
    )
    parser.add_argument(
        '--no-save-video',
        action='store_true',
        help='关闭默认 mp4 导出',
    )
    return parser.parse_args()


def resolve_checkpoint_dir(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f'checkpoint 不存在: {path}')
    if (path / 'actor_agent0.pt').exists():
        return path
    models_dir = path / 'models'
    if models_dir.exists():
        return models_dir
    raise FileNotFoundError(f'未找到 models 目录: {path}')


def load_checkpoint_config(models_dir: Path) -> dict[str, Any]:
    cfg_path = models_dir.parent / 'config.json'
    if not cfg_path.exists():
        raise FileNotFoundError(f'未找到 config.json: {cfg_path}')
    return json.loads(cfg_path.read_text())


def parse_pair(pair_text: str) -> tuple[int, int] | None:
    if pair_text == 'random':
        return None
    parts = [part.strip() for part in pair_text.split(',')]
    if len(parts) != 2:
        raise ValueError('--pair 需要是 random 或形如 1,2')
    primary, secondary = (int(part) for part in parts)
    if primary == secondary:
        raise ValueError('--pair 中两个 walker 不能相同')
    if primary not in (0, 1, 2) or secondary not in (0, 1, 2):
        raise ValueError('--pair 目前只支持 0,1,2')
    return primary, secondary


def build_schedule_candidates(
    args: argparse.Namespace,
) -> list[list[FixedWindowOutageEntry]]:
    fixed_pair = parse_pair(args.pair)
    if fixed_pair is not None:
        ordered_pairs = [fixed_pair]
    else:
        ordered_pairs = [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)]

    return [
        [
            FixedWindowOutageEntry(
                walker_idx=primary_idx,
                trigger_step=args.primary_start,
                restore_step=args.primary_end,
                outage_reduction=args.primary_reduction,
            ),
            FixedWindowOutageEntry(
                walker_idx=secondary_idx,
                trigger_step=args.secondary_start,
                restore_step=args.secondary_end,
                outage_reduction=args.secondary_reduction,
            ),
        ]
        for primary_idx, secondary_idx in ordered_pairs
    ]


def build_env_args(args: argparse.Namespace) -> dict[str, Any]:
    ContinuousOverrideConfig().configure()

    env_cfg = ContinuousEvalEnvConfig()
    env_cfg.scenario = 'raw'
    env_cfg.terminate_reward = -10.0
    env_cfg.terrain_length = 600
    env_cfg.max_cycles = args.max_cycles
    env_cfg.n_walkers = 3
    env_cfg.baseline_compatible_obs = True
    env_cfg.reward_mode = 'pettingzoo_original'
    env_cfg.terrain_roughness = args.terrain_roughness
    env_cfg.responsibility_penalty_enabled = False
    env_cfg.playbook_specs = [
        PlaybookSpec(
            name='stage_switched_rollout_faults',
            impl_id='custom.continuous.fixed_outage',
            params=FixedWindowOutageParams(
                outage_schedule_candidates=build_schedule_candidates(args)
            ),
        )
    ]

    env_args = env_cfg.to_harl_env_args()
    env_args['_use_mmarl_env'] = True
    env_args['_mmarl_env_id'] = EnvId.PETTINGZOO_MW
    env_args['_mmarl_env_cfg'] = env_cfg
    env_args['_mmarl_playbook_specs'] = env_cfg.playbook_specs
    env_args['_mmarl_metric_cfgs'] = env_cfg.metric_cfgs
    env_args['_mmarl_summary_specs'] = env_cfg.summary_specs
    return env_args


def create_primary_runner(
    args: argparse.Namespace,
    algo_args: dict[str, Any],
    env_args: dict[str, Any],
    baseline_dir: Path,
) -> Any:
    runner_args = {
        'env': 'pettingzoo_mw',
        'algo': args.algo,
        'exp_name': 'mw_stage_switched_rollout',
    }
    render_algo_args = deepcopy(algo_args)
    render_algo_args['render']['use_render'] = True
    render_algo_args['render']['render_episodes'] = args.episodes
    render_algo_args['render']['n_render_threads'] = 1
    render_algo_args['seed']['seed'] = args.seed
    render_algo_args['seed']['seed_specify'] = True
    render_algo_args['train']['model_dir'] = str(baseline_dir)

    runner_cls = RUNNER_REGISTRY[args.algo]
    return runner_cls(runner_args, render_algo_args, env_args)


def build_policy_bundle(
    name: str,
    algo: str,
    models_dir: Path,
    raw_cfg: dict[str, Any],
    obs_spaces: list[Any],
    act_spaces: list[Any],
    num_agents: int,
    device: torch.device,
) -> PolicyBundle:
    algo_args = raw_cfg['algo_args']
    model_args = {**algo_args['model'], **algo_args['algo']}
    hidden_sizes = algo_args['model']['hidden_sizes']
    recurrent_n = algo_args['model']['recurrent_n']
    share_param = bool(algo_args['algo']['share_param'])

    if share_param:
        agent = ALGO_REGISTRY[algo](
            model_args,
            obs_spaces[0],
            act_spaces[0],
            device=device,
        )
        state_dict = torch.load(models_dir / 'actor_agent0.pt', map_location=device)
        agent.actor.load_state_dict(state_dict)
        cast(Any, agent).prep_rollout()
        actor = [agent] * num_agents
    else:
        actor = []
        for agent_id in range(num_agents):
            agent = ALGO_REGISTRY[algo](
                model_args,
                obs_spaces[agent_id],
                act_spaces[agent_id],
                device=device,
            )
            state_dict = torch.load(
                models_dir / f'actor_agent{agent_id}.pt',
                map_location=device,
            )
            agent.actor.load_state_dict(state_dict)
            cast(Any, agent).prep_rollout()
            actor.append(agent)

    return PolicyBundle(
        name=name,
        actor=actor,
        recurrent_n=recurrent_n,
        rnn_hidden_size=hidden_sizes[-1],
    )


def select_policy_name(step_idx: int, args: argparse.Namespace) -> str:
    if step_idx < args.primary_start:
        return 'balanced'
    if step_idx < args.secondary_start:
        return 'redistribution'
    if step_idx < args.secondary_end:
        return 'stabilization'
    if step_idx < args.primary_end:
        return 'redistribution'
    return 'balanced'


def print_episode_header(ep_idx: int, args: argparse.Namespace) -> None:
    print(f'\n===== Episode {ep_idx + 1}/{args.episodes} =====')
    print(
        'policy window: '
        f'[0,{args.primary_start}) balanced | '
        f'[{args.primary_start},{args.secondary_start}) redistribution | '
        f'[{args.secondary_start},{args.secondary_end}) stabilization | '
        f'[{args.secondary_end},{args.primary_end}) redistribution | '
        f'[{args.primary_end},{args.max_cycles}) balanced'
    )
    print(
        'fault window: '
        f'primary={args.primary_reduction:.2f}@[{args.primary_start},{args.primary_end}) '
        f'secondary={args.secondary_reduction:.2f}@[{args.secondary_start},{args.secondary_end}) '
        f'pair={args.pair}'
    )


def resolve_episode_video_paths(args: argparse.Namespace) -> list[Path] | None:
    if args.no_save_video:
        return None

    if args.output_dir is not None:
        output_dir = args.output_dir
    elif args.video_path is not None:
        if args.episodes == 1 and args.video_path.suffix.lower() == '.mp4':
            return [args.video_path]
        if args.video_path.suffix.lower() == '.mp4':
            output_dir = args.video_path.parent / args.video_path.stem
        else:
            output_dir = args.video_path
    else:
        run_group = PathManager.generate_run_group('pettingzoo_mw')
        output_dir = DEFAULT_RESULTS_BASE / run_group / 'render'

    return [
        output_dir / f'episode_{episode_idx + 1:02d}.mp4'
        for episode_idx in range(args.episodes)
    ]


def _set_render_mode(obj: Any, mode: str) -> None:
    visited: set[int] = set()
    current = obj
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if hasattr(current, 'render_mode'):
            try:
                current.render_mode = mode
            except AttributeError:
                pass
        current = getattr(current, 'env', None)


def capture_frame(env: Any) -> np.ndarray | None:
    _set_render_mode(env, 'rgb_array')
    frame = env.render()
    _set_render_mode(env, 'human')
    if isinstance(frame, np.ndarray):
        return frame
    return None


def rollout(
    runner: Any,
    policies: dict[str, PolicyBundle],
    args: argparse.Namespace,
    episode_video_paths: list[Path] | None,
) -> None:
    env = runner.envs
    num_agents = runner.num_agents
    env_num = runner.env_num
    assert env_num == 1, '当前脚本只支持单 render env'

    if episode_video_paths is not None:
        print('video outputs:')
        for path in episode_video_paths:
            print(f'  {path}')

    for episode_idx in range(args.episodes):
        print_episode_header(episode_idx, args)
        writer = None
        episode_video_path = None
        if episode_video_paths is not None:
            episode_video_path = episode_video_paths[episode_idx]
            episode_video_path.parent.mkdir(parents=True, exist_ok=True)
            writer = imageio.get_writer(
                str(episode_video_path),
                fps=VIDEO_FPS,
                codec='libx264',
                quality=8,
            )

        try:
            obs, _, available_actions = env.reset()
            if runner.manual_expand_dims:
                obs = np.expand_dims(np.array(obs), axis=0)
                if available_actions is not None:
                    available_actions = np.expand_dims(
                        np.array(available_actions), axis=0
                    )

            runtime = {
                name: {
                    'rnn_states': reset_runtime[0],
                    'masks': reset_runtime[1],
                }
                for name, policy in policies.items()
                for reset_runtime in [policy.reset_runtime(env_num, num_agents)]
            }

            episode_reward = 0.0
            current_stage = None

            if runner.manual_render:
                env.render()
            if writer is not None:
                frame = capture_frame(env)
                if frame is not None:
                    writer.append_data(frame)

            for step_idx in range(args.max_cycles):
                policy_name = select_policy_name(step_idx, args)
                if policy_name != current_stage:
                    current_stage = policy_name
                    print(
                        f'[Episode {episode_idx + 1}] '
                        f'step={step_idx}: switch -> {policy_name}'
                    )

                bundle = policies[policy_name]
                policy_runtime = runtime[policy_name]
                rnn_states = policy_runtime['rnn_states']
                masks = policy_runtime['masks']

                actions_collector = []
                for agent_id in range(num_agents):
                    action, next_rnn_state = bundle.actor[agent_id].act(
                        obs[:, agent_id],
                        rnn_states[:, agent_id],
                        masks[:, agent_id],
                        available_actions[:, agent_id]
                        if available_actions is not None
                        and available_actions[0] is not None
                        else None,
                        deterministic=True,
                    )
                    rnn_states[:, agent_id] = _t2n(next_rnn_state)
                    actions_collector.append(_t2n(action))

                actions = np.array(actions_collector).transpose(1, 0, 2)

                if runner.manual_expand_dims:
                    next_obs, _, rewards, dones, _, next_available_actions = env.step(
                        actions[0]
                    )
                    reward_value = float(np.asarray(rewards[0][0]).reshape(-1)[0])
                    done = bool(dones[0])
                    next_obs = np.expand_dims(np.array(next_obs), axis=0)
                    if next_available_actions is not None:
                        next_available_actions = np.expand_dims(
                            np.array(next_available_actions),
                            axis=0,
                        )
                else:
                    next_obs, _, rewards, dones, _, next_available_actions = env.step(
                        actions
                    )
                    reward_value = float(np.asarray(rewards[0][0][0]).reshape(-1)[0])
                    done = bool(dones[0][0])

                episode_reward += reward_value
                obs = next_obs
                available_actions = next_available_actions

                if runner.manual_render:
                    env.render()
                if writer is not None:
                    frame = capture_frame(env)
                    if frame is not None:
                        writer.append_data(frame)

                if done:
                    print(
                        f'[Episode {episode_idx + 1}] done at step={step_idx + 1}, '
                        f'reward={episode_reward:.2f}'
                    )
                    break
            else:
                print(
                    f'[Episode {episode_idx + 1}] '
                    f'reached max_cycles={args.max_cycles}, '
                    f'reward={episode_reward:.2f}'
                )
        finally:
            if writer is not None:
                writer.close()
                print(f'[Episode {episode_idx + 1}] video saved: {episode_video_path}')

def main() -> None:
    args = parse_args()
    baseline_dir = resolve_checkpoint_dir(args.balanced_checkpoint)
    single_dir = resolve_checkpoint_dir(args.redistribution_checkpoint)
    double_dir = resolve_checkpoint_dir(args.stabilization_checkpoint)

    baseline_cfg = load_checkpoint_config(baseline_dir)
    single_cfg = load_checkpoint_config(single_dir)
    double_cfg = load_checkpoint_config(double_dir)
    env_args = build_env_args(args)
    episode_video_paths = resolve_episode_video_paths(args)

    print('checkpoint paths:')
    print(f'  balanced: {baseline_dir}')
    print(f'  redistribution  : {single_dir}')
    print(f'  stabilization  : {double_dir}')

    runner = create_primary_runner(
        args,
        baseline_cfg['algo_args'],
        env_args,
        baseline_dir,
    )
    try:
        policies = {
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
        rollout(runner, policies, args, episode_video_paths)
    finally:
        runner.close()


if __name__ == '__main__':
    main()
