"""
SUMO 可视化诊断脚本

支持两种运行方式：
- 基线模式：直接运行 fixed/random 信号灯策略
- 模型模式：挂载 MMARL 已训练 checkpoint，复用仓库现有 render runner rollout

输出：
- 全局逐 step 指标 CSV
- 节点级逐 step 指标 CSV
- 汇总 CSV
- 可视化 GIF / MP4
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from mmarl.framework.core.configs.configs import CheckpointConfig
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core.runtime.plugins.optional.render import (
    BaseRenderDataCollector,
    RenderStepContext,
)
from mmarl_custom.customized_envs.sumo_multi_scale.entrypoint import RenderEntrypoint
from mmarl_custom.customized_envs.sumo_multi_scale.exp_config import (
    SCALE_REGISTRY,
    SumoMultiScaleConfig,
    SumoMultiScaleEnvConfig,
    SumoMultiScaleEvalEnvConfig,
    SumoSceneScale,
)
from sumo_rl import SumoEnvironment


DEFAULT_BASELINE_NUM_SECONDS = 3600
DEFAULT_BASELINE_DELTA_TIME = 30
DEFAULT_FPS = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='运行 SUMO 可视化诊断')
    parser.add_argument(
        '--scale',
        choices=['2x2', '3x3', '4x4'],
        default='3x3',
        help='场景规模',
    )
    parser.add_argument(
        '--policy',
        choices=['fixed', 'random'],
        default='fixed',
        help='基线模式下的信号灯策略',
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        default=None,
        help='checkpoint 路径，可直接指向 models/、train/ 或 train/models/',
    )
    parser.add_argument(
        '--from-experiment',
        type=str,
        default=None,
        help='从 sources/new_arch/runs/*/{exp_name} 自动解析最新 checkpoint',
    )
    parser.add_argument(
        '--episodes',
        type=int,
        default=1,
        help='模型模式下渲染的 episode 数，默认 1',
    )
    parser.add_argument(
        '--render-threads',
        type=int,
        default=1,
        help='模型模式下的渲染并行线程数，默认 1',
    )
    parser.add_argument(
        '--num-seconds',
        type=int,
        default=None,
        help='覆盖仿真总秒数；模型模式下默认沿用 eval 配置',
    )
    parser.add_argument(
        '--delta-time',
        type=int,
        default=None,
        help='覆盖控制步长；模型模式下默认沿用配置',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=1,
        help='随机种子',
    )
    parser.add_argument(
        '--frame-stride',
        type=int,
        default=2,
        help='每隔多少个控制步保留一帧',
    )
    parser.add_argument(
        '--output-dir',
        default='outputs/sumo_diagnostics',
        help='输出根目录；实际结果会写到其下的时间戳子目录',
    )
    parser.add_argument(
        '--combination-idx',
        type=int,
        default=None,
        help='模型模式下强制指定 sumo_grid 扰动组合索引',
    )
    parser.add_argument(
        '--video-format',
        choices=['gif', 'mp4', 'both', 'none'],
        default='mp4',
        help='导出视频格式，默认 mp4',
    )
    parser.add_argument(
        '--fps',
        type=int,
        default=DEFAULT_FPS,
        help='导出视频帧率，默认 4',
    )
    parser.add_argument(
        '--annotate-frames',
        action='store_true',
        help='在视频帧左上角标注 control_step/sim_time/phase/瓶颈节点',
    )
    parser.add_argument(
        '--gui',
        action='store_true',
        help='仅基线模式支持；尝试使用 sumo-gui 的 human 模式',
    )
    parser.add_argument(
        '--run-name',
        type=str,
        default=None,
        help='模型模式下写入 runner 的实验名',
    )
    # ════════════════════════════════════════════════════════════════
    # Collapse probe：持续车流注入扰动（覆盖默认 grid playbook）
    # ════════════════════════════════════════════════════════════════
    parser.add_argument(
        '--collapse-rate',
        type=float,
        default=0.0,
        help='持续注入速率（辆/控制步）。> 0 时启用 ContinuousSurge 扰动覆盖默认 grid playbook。'
             '默认 0=关闭，使用 eval 默认 grid playbook',
    )
    parser.add_argument(
        '--collapse-start-step',
        type=int,
        default=50,
        help='扰动最早触发的 episode 步数。前 N 步给系统稳定时间，默认 50',
    )
    parser.add_argument(
        '--collapse-duration',
        type=int,
        default=200,
        help='扰动持续步数。默认 200 步（≈ 6000 仿真秒，对应 delta_time=30）',
    )
    return parser.parse_args()


def resolve_scale(scale: str) -> SumoSceneScale:
    return {
        '2x2': SumoSceneScale.SMALL_2x2,
        '3x3': SumoSceneScale.MEDIUM_3x3,
        '4x4': SumoSceneScale.LARGE_4x4,
    }[scale]


def is_model_mode(args: argparse.Namespace) -> bool:
    return args.checkpoint is not None or args.from_experiment is not None


def build_actions(env: SumoEnvironment, policy: str, step_idx: int) -> dict[str, int]:
    if policy == 'fixed':
        return {ts_id: 0 for ts_id in env.ts_ids}

    actions: dict[str, int] = {}
    for idx, ts_id in enumerate(env.ts_ids):
        n = env.traffic_signals[ts_id].num_green_phases
        actions[ts_id] = (step_idx + idx) % n
    return actions


def phase_label_from_code(phase_code: int) -> str:
    return {
        -1: 'initializing',
        0: 'steady',
        1: 'transient',
        2: 'collapse',
    }.get(phase_code, 'unknown')


def _unwrap_env(env: Any) -> Any:
    current = env
    if hasattr(current, 'envs'):
        envs = getattr(current, 'envs')
        if envs:
            current = envs[0]
    return current


def _extract_env_handles(env: Any) -> tuple[Any, Any]:
    interface_env = _unwrap_env(env)
    root_env = getattr(interface_env, 'root_env', interface_env)
    return interface_env, root_env


def _load_default_font() -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', 18)
    except OSError:
        return ImageFont.load_default()


def annotate_frame(frame: Any, meta: dict[str, float | int | str]) -> np.ndarray:
    frame_array = np.asarray(frame, dtype=np.uint8)
    image = Image.fromarray(frame_array)
    draw = ImageDraw.Draw(image, 'RGBA')
    font = _load_default_font()

    lines = [
        f"step={meta.get('control_step', '')}  sim={meta.get('sim_time', '')}",
        f"phase={meta.get('transient_phase', '')}  q_rate={meta.get('queue_growth_rate', ''):.3f}",
        f"wait_rate={meta.get('waiting_growth_rate', ''):.3f}  t_max={meta.get('network_t_max', ''):.1f}",
        f"bottleneck={meta.get('bottleneck_ts_id', '')}  q={meta.get('bottleneck_queue', '')}",
    ]

    x = 16
    y = 14
    line_height = 24
    box_width = 460
    box_height = 14 + line_height * len(lines) + 10
    draw.rounded_rectangle(
        (x - 8, y - 8, x - 8 + box_width, y - 8 + box_height),
        radius=10,
        fill=(0, 0, 0, 150),
    )
    for idx, line in enumerate(lines):
        draw.text((x, y + idx * line_height), line, fill=(255, 255, 255, 255), font=font)

    return np.asarray(image)


def write_gif(frames: list[Any], output_path: Path, fps: int) -> bool:
    valid_frames = [np.asarray(frame, dtype=np.uint8) for frame in frames if frame is not None]
    if not valid_frames:
        return False
    output_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(output_path, valid_frames, fps=fps)
    return True


def write_mp4(frames: list[Any], output_path: Path, fps: int) -> bool:
    valid_frames = [np.asarray(frame, dtype=np.uint8) for frame in frames if frame is not None]
    if not valid_frames:
        return False
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(output_path, fps=fps)
    try:
        for frame in valid_frames:
            writer.append_data(frame)
    finally:
        writer.close()
    return True


def export_visualizations(
    frames: list[Any],
    frame_records: list[dict[str, float | int | str]],
    output_dir: Path,
    *,
    video_format: str,
    fps: int,
    annotate: bool,
) -> list[Path]:
    if video_format == 'none':
        return []

    outputs: list[Path] = []
    episodes: dict[int, list[tuple[Any, dict[str, float | int | str]]]] = {}
    for frame, meta in zip(frames, frame_records, strict=False):
        if frame is None:
            continue
        episode_idx = int(meta.get('episode_idx', 0))
        episodes.setdefault(episode_idx, []).append((frame, meta))

    for episode_idx in sorted(episodes):
        episode_items = episodes[episode_idx]
        episode_frames = [frame for frame, _ in episode_items]
        if annotate:
            episode_frames = [
                annotate_frame(frame, meta)
                for frame, meta in episode_items
            ]

        if video_format in {'gif', 'both'}:
            gif_path = output_dir / f'episode_{episode_idx:03d}.gif'
            if write_gif(episode_frames, gif_path, fps=fps):
                outputs.append(gif_path)
        if video_format in {'mp4', 'both'}:
            mp4_path = output_dir / f'episode_{episode_idx:03d}.mp4'
            if write_mp4(episode_frames, mp4_path, fps=fps):
                outputs.append(mp4_path)

    return outputs


class SumoDiagnosticsCollector(BaseRenderDataCollector):
    """在 render rollout 中采集 SUMO 时序指标和节点级指标。"""

    def __init__(self, frame_stride: int = 1) -> None:
        self.rows: list[dict[str, float | int | str]] = []
        self.node_rows: list[dict[str, float | int | str]] = []
        self.frames: list[Any] = []
        self.frame_records: list[dict[str, float | int | str]] = []
        self.frame_stride = max(frame_stride, 1)
        self._prev_total_queued: float | None = None
        self._prev_total_waiting: float | None = None
        self._prev_total_speed: float | None = None
        self._prev_node_state: dict[str, dict[str, float]] = {}

    def on_episode_start(self, env: Any, episode_idx: int) -> None:
        self._prev_total_queued = None
        self._prev_total_waiting = None
        self._prev_total_speed = None
        self._prev_node_state = {}

    def _collect_node_rows(
        self,
        *,
        episode_idx: int,
        control_step: int,
        sim_time: float,
        transient_phase: str,
        transient_phase_code: int,
        root_env: Any,
    ) -> tuple[str, float, float, float]:
        delta_time = float(getattr(root_env, 'delta_time', 1) or 1)
        bottleneck_ts_id = ''
        bottleneck_queue = -1.0
        bottleneck_waiting = 0.0
        bottleneck_speed = 0.0

        traffic_signals = getattr(root_env, 'traffic_signals', None)
        if not traffic_signals:
            return bottleneck_ts_id, bottleneck_queue, bottleneck_waiting, bottleneck_speed

        for ts_id, ts in traffic_signals.items():
            queued = float(ts.get_total_queued())
            waiting = float(sum(ts.get_accumulated_waiting_time_per_lane()))
            avg_speed = float(ts.get_average_speed())
            pressure = float(ts.get_pressure())
            lanes_queue = ts.get_lanes_queue()
            lanes_density = ts.get_lanes_density()
            max_lane_queue_ratio = float(max(lanes_queue)) if lanes_queue else 0.0
            mean_lane_queue_ratio = float(np.mean(lanes_queue)) if lanes_queue else 0.0
            max_lane_density = float(max(lanes_density)) if lanes_density else 0.0

            prev = self._prev_node_state.get(ts_id)
            delta_queue = 0.0 if prev is None else queued - prev['queued']
            delta_waiting = 0.0 if prev is None else waiting - prev['waiting']
            speed_drop = 0.0 if prev is None else (prev['avg_speed'] - avg_speed)

            self.node_rows.append(
                {
                    'episode_idx': episode_idx,
                    'control_step': control_step,
                    'sim_time': sim_time,
                    'ts_id': ts_id,
                    'queued_vehicles': queued,
                    'accumulated_waiting_time': waiting,
                    'average_speed': avg_speed,
                    'pressure': pressure,
                    'delta_queued_vehicles': delta_queue,
                    'delta_waiting_time': delta_waiting,
                    'queue_growth_rate': delta_queue / delta_time,
                    'waiting_growth_rate': delta_waiting / delta_time,
                    'speed_drop_rate': speed_drop / delta_time,
                    'max_lane_queue_ratio': max_lane_queue_ratio,
                    'mean_lane_queue_ratio': mean_lane_queue_ratio,
                    'max_lane_density': max_lane_density,
                    'transient_phase': transient_phase,
                    'transient_phase_code': transient_phase_code,
                }
            )

            self._prev_node_state[ts_id] = {
                'queued': queued,
                'waiting': waiting,
                'avg_speed': avg_speed,
            }

            if queued > bottleneck_queue:
                bottleneck_ts_id = ts_id
                bottleneck_queue = queued
                bottleneck_waiting = waiting
                bottleneck_speed = avg_speed

        return bottleneck_ts_id, bottleneck_queue, bottleneck_waiting, bottleneck_speed

    def on_step(self, ctx: RenderStepContext) -> None:
        interface_env, root_env = _extract_env_handles(ctx.env)

        system_info = {}
        if hasattr(root_env, '_get_system_info'):
            system_info = root_env._get_system_info()

        total_running = int(system_info.get('system_total_running', 0))
        total_backlogged = int(system_info.get('system_total_backlogged', 0))
        total_stopped = float(system_info.get('system_total_stopped', 0.0))
        total_waiting = float(system_info.get('system_total_waiting_time', 0.0))
        mean_waiting = float(system_info.get('system_mean_waiting_time', 0.0))
        mean_speed = float(system_info.get('system_mean_speed', 0.0))

        total_queued = total_stopped
        if hasattr(root_env, 'traffic_signals') and root_env.traffic_signals is not None:
            total_queued = float(
                sum(ts.get_total_queued() for ts in root_env.traffic_signals.values())
            )

        delta_time = float(getattr(root_env, 'delta_time', 1) or 1)
        delta_queued = (
            0.0 if self._prev_total_queued is None else total_queued - self._prev_total_queued
        )
        delta_waiting = (
            0.0
            if self._prev_total_waiting is None
            else total_waiting - self._prev_total_waiting
        )
        speed_drop = (
            0.0 if self._prev_total_speed is None else (self._prev_total_speed - mean_speed)
        )
        self._prev_total_queued = total_queued
        self._prev_total_waiting = total_waiting
        self._prev_total_speed = mean_speed

        network_t_max = 0.0
        if hasattr(interface_env, '_get_network_t_max'):
            network_t_max = float(interface_env._get_network_t_max())

        network_dt_max = 0.0
        dt_history = getattr(interface_env, '_dt_max_history', None)
        if dt_history:
            network_dt_max = float(dt_history[-1])

        transient_phase_code = int(getattr(interface_env, '_current_phase', -1))
        transient_phase = phase_label_from_code(transient_phase_code)

        sim_time = float(getattr(root_env, 'sim_step', 0.0))
        rewards = float(np.asarray(ctx.rewards).reshape(-1)[0])

        bottleneck_ts_id, bottleneck_queue, bottleneck_waiting, bottleneck_speed = self._collect_node_rows(
            episode_idx=ctx.episode_idx,
            control_step=ctx.step_idx,
            sim_time=sim_time,
            transient_phase=transient_phase,
            transient_phase_code=transient_phase_code,
            root_env=root_env,
        )

        row = {
            'episode_idx': ctx.episode_idx,
            'control_step': ctx.step_idx,
            'sim_time': sim_time,
            'reward': rewards,
            'system_total_running': total_running,
            'system_total_backlogged': total_backlogged,
            'system_total_stopped': total_stopped,
            'queued_vehicles': total_queued,
            'system_total_waiting_time': total_waiting,
            'system_mean_waiting_time': mean_waiting,
            'system_mean_speed': mean_speed,
            'delta_queued_vehicles': delta_queued,
            'delta_waiting_time': delta_waiting,
            'queue_growth_rate': delta_queued / delta_time,
            'waiting_growth_rate': delta_waiting / delta_time,
            'speed_drop_rate': speed_drop / delta_time,
            'network_t_max': network_t_max,
            'network_dt_max': network_dt_max,
            'transient_phase': transient_phase,
            'transient_phase_code': transient_phase_code,
            'bottleneck_ts_id': bottleneck_ts_id,
            'bottleneck_queue': bottleneck_queue,
            'bottleneck_waiting_time': bottleneck_waiting,
            'bottleneck_average_speed': bottleneck_speed,
        }
        self.rows.append(row)

        if ctx.step_idx % self.frame_stride == 0 and hasattr(root_env, 'render'):
            frame = root_env.render()
            if frame is not None:
                self.frames.append(frame)
                self.frame_records.append(row)

    def get_results(self) -> dict[str, Any]:
        return {
            'metrics_rows': self.rows,
            'node_metrics_rows': self.node_rows,
            'frames': self.frames,
            'frame_records': self.frame_records,
        }


def build_summary(
    df: pd.DataFrame,
    *,
    checkpoint_path: str | None = None,
    checkpoint_source: str | None = None,
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            [
                {
                    'checkpoint_path': checkpoint_path,
                    'checkpoint_source': checkpoint_source,
                }
            ]
        )

    summary: dict[str, float | str | None] = {
        'checkpoint_path': checkpoint_path,
        'checkpoint_source': checkpoint_source,
        'max_system_total_stopped': float(df['system_total_stopped'].max()),
        'max_queued_vehicles': float(df['queued_vehicles'].max()),
        'max_system_total_waiting_time': float(df['system_total_waiting_time'].max()),
        'max_queue_growth_rate': float(df['queue_growth_rate'].max()),
        'max_waiting_growth_rate': float(df['waiting_growth_rate'].max()),
        'max_speed_drop_rate': float(df['speed_drop_rate'].max()),
        'max_network_t_max': float(df['network_t_max'].max()),
        'max_network_dt_max': float(df['network_dt_max'].max()),
    }

    for column in [
        'queue_growth_rate',
        'waiting_growth_rate',
        'speed_drop_rate',
        'network_t_max',
        'network_dt_max',
    ]:
        peak_row = df.loc[df[column].idxmax()]
        summary[f'peak_{column}_step'] = float(peak_row['control_step'])
        summary[f'peak_{column}_sim_time'] = float(peak_row['sim_time'])
        summary[f'peak_{column}_node'] = str(peak_row.get('bottleneck_ts_id', ''))

    transient_df = df[df['transient_phase_code'] == 1]
    collapse_df = df[df['transient_phase_code'] == 2]

    if not transient_df.empty:
        first_transient = transient_df.iloc[0]
        summary['first_transient_step'] = float(first_transient['control_step'])
        summary['first_transient_sim_time'] = float(first_transient['sim_time'])
        summary['first_transient_node'] = str(first_transient.get('bottleneck_ts_id', ''))
    else:
        summary['first_transient_step'] = None
        summary['first_transient_sim_time'] = None
        summary['first_transient_node'] = None

    if not collapse_df.empty:
        first_collapse = collapse_df.iloc[0]
        summary['first_collapse_step'] = float(first_collapse['control_step'])
        summary['first_collapse_sim_time'] = float(first_collapse['sim_time'])
        summary['first_collapse_node'] = str(first_collapse.get('bottleneck_ts_id', ''))
    else:
        summary['first_collapse_step'] = None
        summary['first_collapse_sim_time'] = None
        summary['first_collapse_node'] = None

    if (
        summary['first_transient_sim_time'] is not None
        and summary['first_collapse_sim_time'] is not None
    ):
        summary['lead_time_transient_to_collapse'] = float(
            summary['first_collapse_sim_time'] - summary['first_transient_sim_time']
        )
    else:
        summary['lead_time_transient_to_collapse'] = None

    return pd.DataFrame([summary])


def build_node_summary(node_df: pd.DataFrame) -> pd.DataFrame:
    if node_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, float | int | str]] = []
    for ts_id, group in node_df.groupby('ts_id', sort=True):
        queue_peak = group.loc[group['queued_vehicles'].idxmax()]
        wait_peak = group.loc[group['accumulated_waiting_time'].idxmax()]
        queue_growth_peak = group.loc[group['queue_growth_rate'].idxmax()]
        speed_drop_peak = group.loc[group['speed_drop_rate'].idxmax()]
        rows.append(
            {
                'ts_id': str(ts_id),
                'max_queued_vehicles': float(queue_peak['queued_vehicles']),
                'max_queued_step': float(queue_peak['control_step']),
                'max_queued_sim_time': float(queue_peak['sim_time']),
                'max_waiting_time': float(wait_peak['accumulated_waiting_time']),
                'max_waiting_step': float(wait_peak['control_step']),
                'max_waiting_sim_time': float(wait_peak['sim_time']),
                'max_queue_growth_rate': float(queue_growth_peak['queue_growth_rate']),
                'max_queue_growth_step': float(queue_growth_peak['control_step']),
                'max_queue_growth_sim_time': float(queue_growth_peak['sim_time']),
                'max_speed_drop_rate': float(speed_drop_peak['speed_drop_rate']),
                'max_speed_drop_step': float(speed_drop_peak['control_step']),
                'max_speed_drop_sim_time': float(speed_drop_peak['sim_time']),
            }
        )
    return pd.DataFrame(rows).sort_values('max_queued_vehicles', ascending=False)


def normalize_checkpoint_path(path_str: str) -> Path:
    path = Path(path_str).expanduser()
    if not path.exists():
        raise FileNotFoundError(f'checkpoint 不存在: {path}')

    if path.is_file():
        return path.resolve()

    candidates = [path, path / 'models', path / 'train' / 'models']
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate.resolve()

    raise FileNotFoundError(f'无法从路径解析 models 目录: {path}')


def find_experiment_dir(experiment_name: str) -> Path:
    candidates = sorted(Path('sources/new_arch/runs').glob(f'*/{experiment_name}'))
    if not candidates:
        raise FileNotFoundError(
            f'未找到实验目录: {experiment_name}（搜索路径: sources/new_arch/runs/*/{experiment_name}）'
        )
    return max(candidates, key=lambda candidate: candidate.stat().st_mtime)


def resolve_model_checkpoint(args: argparse.Namespace) -> tuple[Path, str]:
    if args.checkpoint:
        checkpoint_path = normalize_checkpoint_path(args.checkpoint)
        return checkpoint_path, 'checkpoint.path'

    if args.from_experiment:
        experiment_dir = find_experiment_dir(args.from_experiment)
        checkpoint_cfg = CheckpointConfig(from_experiment=args.from_experiment)
        checkpoint_path = checkpoint_cfg.resolve_path(experiment_dir)
        return normalize_checkpoint_path(str(checkpoint_path)), 'checkpoint.from_experiment'

    raise ValueError('模型模式必须提供 --checkpoint 或 --from-experiment')


def override_simulation_horizon(
    env_cfg: SumoMultiScaleEnvConfig | SumoMultiScaleEvalEnvConfig,
    *,
    num_seconds: int | None,
    delta_time: int | None,
) -> None:
    if delta_time is not None:
        env_cfg.delta_time = delta_time
    if num_seconds is not None:
        env_cfg.num_seconds = num_seconds

    if num_seconds is not None or delta_time is not None:
        env_cfg.max_cycles = max(1, (env_cfg.num_seconds // env_cfg.delta_time) - 1)


def model_output_name(args: argparse.Namespace) -> str:
    if args.from_experiment:
        return f'{args.scale}_model_{args.from_experiment}'
    if args.checkpoint:
        checkpoint_name = Path(args.checkpoint).expanduser().resolve().parent.name
        return f'{args.scale}_model_{checkpoint_name}'
    return f'{args.scale}_model'


def apply_continuous_surge_override(
    env_cfg: SumoMultiScaleEvalEnvConfig,
    rate: float,
    start_step: int,
    duration: int,
) -> None:
    """
    Collapse probe 专用：用单 stage 持续注入 playbook 替换默认 grid playbook

    rate <= 0 时跳过；否则：
        1. 构造 SumoCurriculumPlaybook，stage 类型 CONTINUOUS_SURGE，固定速率
        2. 把它写到 eval_env_cfg 的 eval_playbook_specs（entrypoint 会自动复制到
           playbook_specs），覆盖原默认的 custom.sumo.grid

    :param env_cfg: SUMO multi-scale eval env config
    :param rate: 辆/控制步（支持亚速率，如 0.5）
    :param start_step: 扰动最早触发的 episode 步数（前 N 步让系统稳定）
    :param duration: 持续注入的步数
    """
    if rate <= 0:
        return

    # ────────────────────────────────────────────────────────────
    # 延迟 import 避免污染基线模式（基线不需要 playbook 元素）
    # ────────────────────────────────────────────────────────────
    from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
    from mmarl_custom.customized_envs.sumo_transient.overrides.sumo_curriculum_playbook import (
        SumoCurriculumParams,
        SumoEventType,
        SumoStageParams,
    )

    spec = PlaybookSpec(
        name='collapse_continuous_surge',
        impl_id='custom.sumo.curriculum',
        params=SumoCurriculumParams(
            min_trigger_step=start_step,
            disturbance_duration=duration,
            stages=[
                SumoStageParams(
                    start_step=0,
                    end_step=10_000_000,
                    event_type=SumoEventType.CONTINUOUS_SURGE,
                    trigger_prob=1.0,            # 一定触发，无需多次抛骰子
                    continuous_rate_min=rate,    # 固定速率，复现性好
                    continuous_rate_max=rate,
                ),
            ],
        ),
    )

    # 同时设两个字段：
    # - eval_playbook_specs 是 entrypoint 的 raw 入口
    # - playbook_specs 是 entrypoint 内部最终消费的字段
    env_cfg.eval_playbook_specs = [spec]
    env_cfg.playbook_specs = [spec]


def apply_combination_idx_override(
    env_cfg: SumoMultiScaleEvalEnvConfig,
    combination_idx: int | None,
) -> None:
    if combination_idx is None:
        return

    playbook_specs = env_cfg.eval_playbook_specs or []
    for spec in playbook_specs:
        if getattr(spec, 'impl_id', None) != 'custom.sumo.grid':
            continue
        params = getattr(spec, 'params', None)
        if params is None:
            continue
        setattr(params, 'forced_combination_idx', combination_idx)
        return

    raise ValueError('未在 eval_playbook_specs 中找到 custom.sumo.grid，无法设置 --combination-idx')


def build_output_name(args: argparse.Namespace) -> str:
    base_name = (
        model_output_name(args)
        if is_model_mode(args)
        else f'{args.scale}_{args.policy}'
    )
    if args.combination_idx is not None:
        base_name = f'{base_name}_combo{args.combination_idx:02d}'
    return base_name


def build_output_dir(args: argparse.Namespace) -> Path:
    timestamp = datetime.now().strftime('%y%m%d-%H%M%S')
    return Path(args.output_dir) / f'{timestamp}-{build_output_name(args)}'


def run_baseline_mode(
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    list[Any],
    list[dict[str, float | int | str]],
    str | None,
    str | None,
]:
    scale = resolve_scale(args.scale)
    scale_cfg = SCALE_REGISTRY[scale]

    output_dir.mkdir(parents=True, exist_ok=True)

    render_mode = 'human' if args.gui else 'rgb_array'
    env = SumoEnvironment(
        net_file=scale_cfg.net_file,
        route_file=scale_cfg.route_file,
        use_gui=args.gui,
        render_mode=render_mode,
        num_seconds=args.num_seconds or DEFAULT_BASELINE_NUM_SECONDS,
        delta_time=args.delta_time or DEFAULT_BASELINE_DELTA_TIME,
        min_green=5,
        yellow_time=2,
        sumo_seed=args.seed,
        sumo_warnings=False,
        add_system_info=True,
        add_per_agent_info=True,
    )

    rows: list[dict[str, float | int | str]] = []
    node_rows: list[dict[str, float | int | str]] = []
    frames: list[Any] = []
    frame_records: list[dict[str, float | int | str]] = []
    prev_total_stopped: float | None = None
    prev_total_waiting: float | None = None
    prev_total_speed: float | None = None
    prev_node_state: dict[str, dict[str, float]] = {}

    try:
        env.reset()
        step_idx = 0
        done = {'__all__': False}

        while not done['__all__']:
            actions = build_actions(env, args.policy, step_idx)
            _, _, done, info = env.step(action=actions)

            total_stopped = float(info.get('system_total_stopped', 0.0))
            total_waiting = float(info.get('system_total_waiting_time', 0.0))
            mean_waiting = float(info.get('system_mean_waiting_time', 0.0))
            mean_speed = float(info.get('system_mean_speed', 0.0))
            total_running = int(info.get('system_total_running', 0))
            total_backlogged = int(info.get('system_total_backlogged', 0))
            delta_time = float(args.delta_time or DEFAULT_BASELINE_DELTA_TIME)

            delta_stopped = (
                0.0 if prev_total_stopped is None else total_stopped - prev_total_stopped
            )
            delta_waiting = (
                0.0 if prev_total_waiting is None else total_waiting - prev_total_waiting
            )
            speed_drop = 0.0 if prev_total_speed is None else (prev_total_speed - mean_speed)
            prev_total_stopped = total_stopped
            prev_total_waiting = total_waiting
            prev_total_speed = mean_speed

            bottleneck_ts_id = ''
            bottleneck_queue = -1.0
            bottleneck_waiting = 0.0
            bottleneck_speed = 0.0
            for ts_id, ts in env.traffic_signals.items():
                queued = float(ts.get_total_queued())
                waiting = float(sum(ts.get_accumulated_waiting_time_per_lane()))
                avg_speed = float(ts.get_average_speed())
                pressure = float(ts.get_pressure())
                lanes_queue = ts.get_lanes_queue()
                lanes_density = ts.get_lanes_density()
                max_lane_queue_ratio = float(max(lanes_queue)) if lanes_queue else 0.0
                mean_lane_queue_ratio = float(np.mean(lanes_queue)) if lanes_queue else 0.0
                max_lane_density = float(max(lanes_density)) if lanes_density else 0.0
                prev = prev_node_state.get(ts_id)
                delta_queue = 0.0 if prev is None else queued - prev['queued']
                delta_wait = 0.0 if prev is None else waiting - prev['waiting']
                node_speed_drop = 0.0 if prev is None else (prev['avg_speed'] - avg_speed)
                node_rows.append(
                    {
                        'episode_idx': 0,
                        'control_step': step_idx,
                        'sim_time': float(info['step']),
                        'ts_id': ts_id,
                        'queued_vehicles': queued,
                        'accumulated_waiting_time': waiting,
                        'average_speed': avg_speed,
                        'pressure': pressure,
                        'delta_queued_vehicles': delta_queue,
                        'delta_waiting_time': delta_wait,
                        'queue_growth_rate': delta_queue / delta_time,
                        'waiting_growth_rate': delta_wait / delta_time,
                        'speed_drop_rate': node_speed_drop / delta_time,
                        'max_lane_queue_ratio': max_lane_queue_ratio,
                        'mean_lane_queue_ratio': mean_lane_queue_ratio,
                        'max_lane_density': max_lane_density,
                        'transient_phase': 'unavailable',
                        'transient_phase_code': -1,
                    }
                )
                prev_node_state[ts_id] = {
                    'queued': queued,
                    'waiting': waiting,
                    'avg_speed': avg_speed,
                }
                if queued > bottleneck_queue:
                    bottleneck_ts_id = ts_id
                    bottleneck_queue = queued
                    bottleneck_waiting = waiting
                    bottleneck_speed = avg_speed

            row = {
                'episode_idx': 0,
                'control_step': step_idx,
                'sim_time': float(info['step']),
                'reward': 0.0,
                'system_total_running': total_running,
                'system_total_backlogged': total_backlogged,
                'system_total_stopped': total_stopped,
                'queued_vehicles': total_stopped,
                'system_total_waiting_time': total_waiting,
                'system_mean_waiting_time': mean_waiting,
                'system_mean_speed': mean_speed,
                'delta_queued_vehicles': delta_stopped,
                'delta_waiting_time': delta_waiting,
                'queue_growth_rate': delta_stopped / delta_time,
                'waiting_growth_rate': delta_waiting / delta_time,
                'speed_drop_rate': speed_drop / delta_time,
                'network_t_max': np.nan,
                'network_dt_max': np.nan,
                'transient_phase': 'unavailable',
                'transient_phase_code': -1,
                'bottleneck_ts_id': bottleneck_ts_id,
                'bottleneck_queue': bottleneck_queue,
                'bottleneck_waiting_time': bottleneck_waiting,
                'bottleneck_average_speed': bottleneck_speed,
            }
            rows.append(row)

            if not args.gui and step_idx % max(args.frame_stride, 1) == 0:
                frame = env.render()
                if frame is not None:
                    frames.append(frame)
                    frame_records.append(row)

            step_idx += 1

    finally:
        env.close()

    return (
        pd.DataFrame(rows),
        pd.DataFrame(node_rows),
        frames,
        frame_records,
        None,
        None,
    )


def run_model_mode(
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    list[Any],
    list[dict[str, float | int | str]],
    str,
    str,
]:
    scale = resolve_scale(args.scale)
    checkpoint_path, checkpoint_source = resolve_model_checkpoint(args)

    cfg = SumoMultiScaleConfig(mode=RunMode.RENDER)
    cfg.wandb.enabled = False
    cfg.env_cfg = SumoMultiScaleEnvConfig(scale=scale)
    cfg.eval_env_cfg = SumoMultiScaleEvalEnvConfig(scale=scale)

    override_simulation_horizon(
        cfg.env_cfg,
        num_seconds=args.num_seconds,
        delta_time=args.delta_time,
    )
    override_simulation_horizon(
        cfg.eval_env_cfg,
        num_seconds=args.num_seconds,
        delta_time=args.delta_time,
    )
    apply_combination_idx_override(cfg.eval_env_cfg, args.combination_idx)
    apply_continuous_surge_override(
        cfg.eval_env_cfg,
        rate=args.collapse_rate,
        start_step=args.collapse_start_step,
        duration=args.collapse_duration,
    )

    cfg.eval_algo_cfg.seed.seed = args.seed
    cfg.eval_algo_cfg.render.render_episodes = args.episodes
    cfg.eval_algo_cfg.render.n_render_threads = args.render_threads
    cfg.eval_algo_cfg.render.use_render = True

    experiment = cfg.to_experiment()
    entrypoint = RenderEntrypoint(
        experiment=experiment,
        checkpoint=CheckpointConfig(path=str(checkpoint_path)),
    )
    entrypoint._new_arch_results_dir = output_dir

    run_name = args.run_name or model_output_name(args)
    entrypoint._build_runner_with_checkpoint(
        mode='render',
        exp_name=run_name,
        checkpoint_path=str(checkpoint_path),
    )

    collector = SumoDiagnosticsCollector(frame_stride=args.frame_stride)
    if entrypoint._runner is None:
        raise RuntimeError('runner 初始化失败')

    entrypoint._runner.set_render_collector(collector)
    entrypoint._runner.render('rgb_array')

    if entrypoint._runner is not None:
        entrypoint._runner.close()

    return (
        pd.DataFrame(collector.rows),
        pd.DataFrame(collector.node_rows),
        collector.frames,
        collector.frame_records,
        str(checkpoint_path),
        checkpoint_source,
    )


def main() -> None:
    args = parse_args()

    if args.gui and is_model_mode(args):
        raise ValueError('模型模式暂不支持 --gui，请使用导出的 GIF/MP4')

    output_dir = build_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    if is_model_mode(args):
        (
            df,
            node_df,
            frames,
            frame_records,
            checkpoint_path,
            checkpoint_source,
        ) = run_model_mode(args, output_dir)
    else:
        (
            df,
            node_df,
            frames,
            frame_records,
            checkpoint_path,
            checkpoint_source,
        ) = run_baseline_mode(args, output_dir)

    csv_path = output_dir / 'metrics.csv'
    df.to_csv(csv_path, index=False)

    node_csv_path = output_dir / 'node_metrics.csv'
    node_df.to_csv(node_csv_path, index=False)

    summary_df = build_summary(
        df,
        checkpoint_path=checkpoint_path,
        checkpoint_source=checkpoint_source,
    )
    summary_path = output_dir / 'summary.csv'
    summary_df.to_csv(summary_path, index=False)

    node_summary_df = build_node_summary(node_df)
    node_summary_path = output_dir / 'node_summary.csv'
    node_summary_df.to_csv(node_summary_path, index=False)

    exported_videos = export_visualizations(
        frames,
        frame_records,
        output_dir,
        video_format=args.video_format,
        fps=args.fps,
        annotate=args.annotate_frames,
    )

    print(f'输出目录: {output_dir}')
    print(f'全局指标文件: {csv_path}')
    print(f'节点指标文件: {node_csv_path}')
    print(f'全局汇总文件: {summary_path}')
    print(f'节点汇总文件: {node_summary_path}')
    if checkpoint_path is not None:
        print(f'checkpoint: {checkpoint_path}')
    if exported_videos:
        for video_path in exported_videos:
            print(f'可视化文件: {video_path}')
    else:
        print('未导出可视化文件：当前没有抓到有效帧')


if __name__ == '__main__':
    main()
