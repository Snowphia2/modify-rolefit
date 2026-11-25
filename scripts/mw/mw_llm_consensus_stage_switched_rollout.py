#!/usr/bin/env python
"""
MultiWalker 论文式统一协同调度 rollout。

职责分层：
- 共识 LLM：每个 walker 以本地观测独立提出目标策略
- 多数投票：确定性聚合所有提案为唯一 target_stage
- 任务控制器：根据 target_stage 决定是否真正切换 actor
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from harl.common.llm_role import LLMConfig
from harl.envs.pettingzoo_mw_llm.consensus.independent import (
    IndependentMWConsensusScheduler,
)
from harl.envs.pettingzoo_mw_llm.llm.manager import PettingZooMWLLMManager
from harl.envs.pettingzoo_mw_llm.trigger import (
    MWLLMTriggerDecision,
    MWLLMRuntimeTrigger,
    build_mw_llm_runtime_trigger,
)

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.mw.mw_stage_switched_compare import (
    SURVIVAL_HORIZONS,
    _count_angle_stable_steps,
)
from scripts.mw.mw_stage_switched_rollout import (
    BALANCED_CHECKPOINT,
    STABILIZATION_CHECKPOINT,
    REDISTRIBUTION_CHECKPOINT,
    PolicyBundle,
    build_env_args,
    build_policy_bundle,
    capture_frame,
    create_primary_runner,
    load_checkpoint_config,
    resolve_checkpoint_dir,
    resolve_episode_video_paths,
)

DEFAULT_LLM_MODEL = "gpt-5.4"
DEFAULT_LLM_BASE_URL = "https://api.gpt.ge/v1"
VIDEO_FPS = 50


@dataclass(frozen=True)
class ConsensusEpisodeSummary:
    episode_idx: int
    reward: float
    steps_survived: int
    final_stage: str
    llm_switches: int
    ltsr: int
    sr: int
    package_dx: float
    max_abs_package_angle_deg: float
    angle_below_5deg_steps: dict[int, int]


@dataclass
class StageController:
    """管理当前 stage 与切换抖动控制。"""

    current_stage: str
    confirm_hits: int
    min_hold_steps: int
    last_switch_step: int = 0
    pending_stage: str | None = None
    pending_hits: int = 0

    def observe(self, target_stage: str, step_idx: int) -> tuple[str, bool]:
        """输入 target_stage，返回 (confirmed_stage, switched)。"""
        if target_stage == self.current_stage:
            self.pending_stage = None
            self.pending_hits = 0
            return self.current_stage, False

        if step_idx - self.last_switch_step < self.min_hold_steps:
            return self.current_stage, False

        if self.pending_stage != target_stage:
            self.pending_stage = target_stage
            self.pending_hits = 1
        else:
            self.pending_hits += 1

        if self.pending_hits < self.confirm_hits:
            return self.current_stage, False

        self.current_stage = target_stage
        self.last_switch_step = step_idx
        self.pending_stage = None
        self.pending_hits = 0
        return self.current_stage, True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MultiWalker: per-walker LLM proposal -> majority vote -> actor switch rollout"
    )
    parser.add_argument("--episodes", type=int, default=5, help="渲染多少个 episode")
    parser.add_argument("--seed", type=int, default=1, help="环境种子")
    parser.add_argument(
        "--algo",
        default="mappo",
        help="算法名，应与 checkpoint 训练时一致",
    )
    parser.add_argument(
        "--balanced-checkpoint",
        type=Path,
        default=BALANCED_CHECKPOINT,
        help="balanced checkpoint（models 目录或其父目录）",
    )
    parser.add_argument(
        "--redistribution-checkpoint",
        type=Path,
        default=REDISTRIBUTION_CHECKPOINT,
        help="单故障 checkpoint（models 目录或其父目录）",
    )
    parser.add_argument(
        "--stabilization-checkpoint",
        type=Path,
        default=STABILIZATION_CHECKPOINT,
        help="双故障 checkpoint（models 目录或其父目录）",
    )
    parser.add_argument(
        "--pair",
        type=str,
        default="random",
        help="故障 pair，格式如 1,2；默认 random 表示每个 episode 随机两人",
    )
    parser.add_argument("--max-cycles", type=int, default=1000, help="单回合最大步数")
    parser.add_argument("--primary-start", type=int, default=250, help="主故障开始步数")
    parser.add_argument("--primary-end", type=int, default=800, help="主故障恢复步数")
    parser.add_argument(
        "--secondary-start", type=int, default=500, help="次故障开始步数"
    )
    parser.add_argument("--secondary-end", type=int, default=700, help="次故障恢复步数")
    parser.add_argument(
        "--primary-reduction",
        type=float,
        default=0.2,
        help="主故障强度（动作降额比例）",
    )
    parser.add_argument(
        "--secondary-reduction",
        type=float,
        default=0.45,
        help="次故障强度（动作降额比例）",
    )
    parser.add_argument(
        "--terrain-roughness",
        type=float,
        default=1.6,
        help="地面粗糙度；值越大通常地形起伏越强",
    )
    parser.add_argument(
        "--angle-threshold-deg",
        type=float,
        default=5.0,
        help="SR 的 payload 倾角阈值（度）",
    )
    parser.add_argument(
        "--llm-model",
        default=DEFAULT_LLM_MODEL,
        help="每个 walker 独立提案使用的 LLM 模型名；覆盖脚本顶部默认值",
    )
    parser.add_argument(
        "--llm-base-url",
        default=DEFAULT_LLM_BASE_URL,
        help="每个 walker 独立提案使用的 LLM API 端点；覆盖脚本顶部默认值",
    )
    parser.add_argument(
        "--llm-frequency",
        type=int,
        default=100,
        help="每多少 env step 触发一次共识 LLM",
    )
    parser.add_argument(
        "--llm-step-offset",
        type=int,
        default=20,
        help="固定周期调用的步偏移；默认 frequency=100 时在 120,220,320... 调用",
    )
    parser.add_argument(
        "--llm-trigger-angle-rad",
        type=float,
        default=0.1,
        help="|package.angle| 达到该阈值时，额外补调一次 LLM（取绝对值）",
    )
    parser.add_argument(
        "--llm-trigger-detach-coverage",
        type=float,
        default=0.05,
        help="support_coverage 低于该阈值，或已脱出包裹边缘时，额外补调一次 LLM",
    )
    parser.add_argument(
        "--llm-trigger-cooldown",
        type=int,
        default=20,
        help="补充触发后的冷却步数，避免连续高频调用 LLM",
    )
    parser.add_argument(
        "--llm-trigger-mode",
        choices=["off", "hybrid"],
        default="off",
        help="是否启用额外 trigger 触发；off=仅固定时机，hybrid=固定时机+trigger",
    )
    parser.add_argument(
        "--consensus-llm-model",
        default=None,
        help="共识 LLM 模型名；不传则复用 --llm-model",
    )
    parser.add_argument(
        "--consensus-llm-base-url",
        default=None,
        help="共识 LLM API 端点；不传则复用 --llm-base-url",
    )
    parser.add_argument(
        "--stage-confirmations",
        type=int,
        default=1,
        help="同一 target 连续命中几次后才真正切 stage",
    )
    parser.add_argument(
        "--min-stage-hold-steps",
        type=int,
        default=0,
        help="一次切换后至少维持多少步，避免 stage 抖动",
    )
    parser.add_argument(
        "--initial-stage",
        choices=["balanced", "redistribution", "stabilization"],
        default="balanced",
        help="episode 开始时使用哪套策略",
    )
    parser.add_argument(
        "--video-path",
        type=Path,
        default=None,
        help="兼容参数：若 episodes=1 可直接指定单个 mp4；episodes>1 时会转成目录分集输出",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="输出目录；不传则自动生成到 results/.../render/",
    )
    parser.add_argument(
        "--no-save-video",
        action="store_true",
        help="关闭默认 mp4 导出",
    )
    return parser.parse_args()


def setup_llm_env(model: str, base_url: str) -> None:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print(
            "[ERROR] 缺少 OPENAI_API_KEY。请先 export，例如：\n"
            "    export OPENAI_API_KEY=sk-你的真实key",
            file=sys.stderr,
        )
        sys.exit(2)
    os.environ["OPENAI_MODEL"] = model
    os.environ["OPENAI_BASE_URL"] = base_url


def build_consensus_llm_config(args: argparse.Namespace) -> LLMConfig:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY 未设置，无法初始化共识 LLM")
    return LLMConfig(
        model=args.consensus_llm_model or args.llm_model,
        api_key=api_key,
        base_url=args.consensus_llm_base_url or args.llm_base_url,
    )



def build_llm_trigger(args: argparse.Namespace) -> MWLLMRuntimeTrigger:
    return build_mw_llm_runtime_trigger(
        angle_threshold_rad=args.llm_trigger_angle_rad,
        detach_coverage_threshold=args.llm_trigger_detach_coverage,
        cooldown_steps=max(args.llm_trigger_cooldown, 0),
    )


def should_fire_role_llm(
    args: argparse.Namespace,
    trigger: MWLLMRuntimeTrigger,
    llm_manager: PettingZooMWLLMManager,
    llm_obses: list[np.ndarray],
    cur_step: int,
    last_llm_step: int | None,
) -> tuple[bool, str, MWLLMTriggerDecision]:
    periodic_start = args.llm_frequency + args.llm_step_offset
    periodic = (
        cur_step >= periodic_start
        and (cur_step - args.llm_step_offset) % args.llm_frequency == 0
    )
    trigger_decision = MWLLMTriggerDecision(triggered=False)
    if args.llm_trigger_mode != "off":
        trigger_decision = trigger.evaluate(
            llm_manager,
            llm_obses,
            cur_step,
            last_llm_step,
        )
    reasons: list[str] = []
    if periodic:
        reasons.append(f"periodic@{args.llm_frequency}+{args.llm_step_offset}")
    if trigger_decision.triggered:
        reasons.append(trigger_decision.reason)
    return periodic or trigger_decision.triggered, " | ".join(reasons), trigger_decision


def extract_llm_obses(obs_batch: Any) -> list[np.ndarray]:
    """从 runner 使用的 batched obs 中抽出单 env 的 agent obs 列表。"""
    first_env_obs = obs_batch[0]
    return [np.asarray(agent_obs) for agent_obs in first_env_obs]


def resolve_stage_switch_log_path(
    args: argparse.Namespace,
    episode_video_paths: list[Path] | None,
) -> Path:
    env_path = os.environ.get("STAGE_SWITCH_LLM_LOG_PATH")
    if env_path:
        return Path(env_path)

    if episode_video_paths:
        return episode_video_paths[0].parent / "stage_switch_llm.jsonl"

    output_dir_arg = getattr(args, "output_dir", None)
    video_path_arg = getattr(args, "video_path", None)

    if output_dir_arg is not None:
        output_dir = output_dir_arg
    elif video_path_arg is not None:
        if args.episodes == 1 and video_path_arg.suffix.lower() == ".mp4":
            return video_path_arg.parent / "stage_switch_llm.jsonl"
        if video_path_arg.suffix.lower() == ".mp4":
            output_dir = video_path_arg.parent / video_path_arg.stem
        else:
            output_dir = video_path_arg
    else:
        from scripts.mw.mw_stage_switched_rollout import DEFAULT_RESULTS_BASE
        from mmarl.framework.core.runtime.plugins.core.path_manager.path_manager import (
            PathManager,
        )

        run_group = PathManager.generate_run_group("pettingzoo_mw")
        output_dir = DEFAULT_RESULTS_BASE / run_group / "render"

    return output_dir / "stage_switch_llm.jsonl"


def resolve_llm_trace_dir(
    args: argparse.Namespace,
    episode_video_paths: list[Path] | None,
) -> Path:
    env_dir = os.environ.get("LLM_TRACE_DIR")
    if env_dir:
        return Path(env_dir)

    if episode_video_paths:
        return episode_video_paths[0].parent / "llm_traces"

    output_dir_arg = getattr(args, "output_dir", None)
    video_path_arg = getattr(args, "video_path", None)

    if output_dir_arg is not None:
        output_dir = output_dir_arg
    elif video_path_arg is not None:
        if args.episodes == 1 and video_path_arg.suffix.lower() == ".mp4":
            return video_path_arg.parent / "llm_traces"
        if video_path_arg.suffix.lower() == ".mp4":
            output_dir = video_path_arg.parent / video_path_arg.stem
        else:
            output_dir = video_path_arg
    else:
        from scripts.mw.mw_stage_switched_rollout import DEFAULT_RESULTS_BASE
        from mmarl.framework.core.runtime.plugins.core.path_manager.path_manager import (
            PathManager,
        )

        run_group = PathManager.generate_run_group("pettingzoo_mw")
        output_dir = DEFAULT_RESULTS_BASE / run_group / "render"

    return output_dir / "llm_traces"


def write_llm_trace(
    trace_dir: Path,
    *,
    episode_idx: int,
    step_idx: int,
    llm_manager: PettingZooMWLLMManager,
    selector_output: Any,
    confirmed_stage: str,
    switched: bool,
    selector_mode: str,
    llm_fire_reason: str = "",
    trigger_decision: MWLLMTriggerDecision | None = None,
) -> Path:
    trace_dir.mkdir(parents=True, exist_ok=True)
    trace_path = trace_dir / f"episode_{episode_idx + 1:02d}_step_{step_idx:04d}.json"
    payload = {
        "episode": episode_idx + 1,
        "step": step_idx,
        "selector_mode": selector_mode,
        "consensus_llm": {
            "target_stage": selector_output.target_stage,
            "proposals": getattr(selector_output, "proposals", {}),
            "votes": {
                stage: list(getattr(selector_output, "proposals", {}).values()).count(stage)
                for stage in ("balanced", "redistribution", "stabilization")
            },
            "reasoning": getattr(selector_output, "reasoning", ""),
            "tokens": getattr(selector_output, "tokens", -1),
            "time_sec": getattr(selector_output, "time_sec", -1.0),
            "prompt": getattr(selector_output, "prompt", ""),
            "response_raw": getattr(selector_output, "response_raw", ""),
        },
        "controller": {
            "confirmed_stage": confirmed_stage,
            "switched": switched,
        },
        "trigger": {
            "fire_reason": llm_fire_reason,
            "angle_triggered": bool(
                getattr(trigger_decision, "angle_triggered", False)
            ),
            "detach_triggered": bool(
                getattr(trigger_decision, "detach_triggered", False)
            ),
            "abs_package_angle_rad": float(
                getattr(trigger_decision, "abs_package_angle_rad", 0.0)
            ),
            "abs_package_angle_deg": float(
                np.rad2deg(getattr(trigger_decision, "abs_package_angle_rad", 0.0))
            ),
            "detached_walkers": list(getattr(trigger_decision, "detached_walkers", [])),
        },
    }
    trace_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return trace_path


def print_rollout_header(args: argparse.Namespace) -> None:
    print("LLM consensus stage-switched rollout")
    print(
        "  stage_switch_log_path : "
        f"{os.environ.get('STAGE_SWITCH_LLM_LOG_PATH', '(disabled)')}"
    )
    print(f"  llm_trace_dir         : {os.environ.get('LLM_TRACE_DIR', '(disabled)')}")
    print(f"  consensus_llm_model   : {args.llm_model}")
    print(f"  consensus_llm_base_url: {args.llm_base_url}")
    print("  consensus             : 每个 walker 并发独立提案，按多数投票决定全局 stage")
    print(f"  llm_frequency         : {args.llm_frequency}")
    print(f"  llm_step_offset       : {args.llm_step_offset}")
    print(f"  llm_trigger_mode      : {args.llm_trigger_mode}")
    if args.llm_trigger_mode != "off":
        print(
            "  llm_trigger           : "
            f"abs(angle)>={args.llm_trigger_angle_rad:.3f}rad OR "
            f"detach(coverage<={args.llm_trigger_detach_coverage:.2f}/margin<0), "
            f"cooldown={args.llm_trigger_cooldown}"
        )
    print(f"  stage_confirmations   : {args.stage_confirmations}")
    print(f"  min_hold_steps        : {args.min_stage_hold_steps}")
    print(f"  initial_stage         : {args.initial_stage}")
    print(
        "  fault window          : "
        f"primary={args.primary_reduction:.2f}@[{args.primary_start},{args.primary_end}) "
        f"secondary={args.secondary_reduction:.2f}@[{args.secondary_start},{args.secondary_end}) "
        f"pair={args.pair}"
    )


def build_llm_manager(env: Any) -> PettingZooMWLLMManager:
    if not hasattr(env, "cur_roles"):
        env.cur_roles = {}
    return PettingZooMWLLMManager(
        parent_env=env,
        env=env,
        real_env=env.root_env,
        llm_config=None,
    )


def rollout(
    runner: Any,
    policies: dict[str, PolicyBundle],
    llm_manager: PettingZooMWLLMManager,
    stage_selector: IndependentMWConsensusScheduler,
    args: argparse.Namespace,
    episode_video_paths: list[Path] | None,
    llm_trace_dir: Path,
) -> list[ConsensusEpisodeSummary]:
    env = runner.envs
    num_agents = runner.num_agents
    env_num = runner.env_num
    assert env_num == 1, "当前脚本只支持单 render env"

    results: list[ConsensusEpisodeSummary] = []

    if episode_video_paths is not None:
        print("video outputs:")
        for path in episode_video_paths:
            print(f"  {path}")

    for episode_idx in range(args.episodes):
        print(f"\n===== Episode {episode_idx + 1}/{args.episodes} =====")
        print_rollout_header(args)
        writer = None
        episode_video_path = None
        if episode_video_paths is not None:
            episode_video_path = episode_video_paths[episode_idx]
            episode_video_path.parent.mkdir(parents=True, exist_ok=True)
            writer = imageio.get_writer(
                str(episode_video_path),
                fps=VIDEO_FPS,
                codec="libx264",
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
                    "rnn_states": reset_runtime[0],
                    "masks": reset_runtime[1],
                }
                for name, policy in policies.items()
                for reset_runtime in [policy.reset_runtime(env_num, num_agents)]
            }

            controller = StageController(
                current_stage=args.initial_stage,
                confirm_hits=max(args.stage_confirmations, 1),
                min_hold_steps=max(args.min_stage_hold_steps, 0),
            )
            llm_trigger = build_llm_trigger(args)
            last_llm_step: int | None = None
            episode_reward = 0.0
            steps_survived = 0
            llm_switches = 0
            root_env = env.root_env
            package_x_start = float(root_env.package.position.x)
            max_abs_angle_deg = abs(float(np.rad2deg(root_env.package.angle)))
            angle_violation = max_abs_angle_deg >= args.angle_threshold_deg
            fallen = bool(np.any(root_env.fallen_walkers))
            game_over = bool(root_env.game_over)
            angle_below_threshold_counts = {horizon: 0 for horizon in SURVIVAL_HORIZONS}
            current_stage = ""

            if runner.manual_render:
                env.render()
            if writer is not None:
                frame = capture_frame(env)
                if frame is not None:
                    writer.append_data(frame)

            for step_idx in range(args.max_cycles):
                if controller.current_stage != current_stage:
                    current_stage = controller.current_stage
                    print(
                        f"[Episode {episode_idx + 1}] "
                        f"step={step_idx}: switch -> {current_stage}"
                    )

                bundle = policies[current_stage]
                policy_runtime = runtime[current_stage]
                rnn_states = policy_runtime["rnn_states"]
                masks = policy_runtime["masks"]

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
                    rnn_states[:, agent_id] = next_rnn_state.detach().cpu().numpy()
                    actions_collector.append(action.detach().cpu().numpy())

                actions = np.array(actions_collector).transpose(1, 0, 2)
                actions = np.clip(actions, -1.0, 1.0)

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
                steps_survived = step_idx + 1
                root_env = env.root_env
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
                obs = next_obs
                available_actions = next_available_actions

                cur_step = int(getattr(env, "cur_step", step_idx + 1))
                llm_obses = extract_llm_obses(obs)
                llm_fired, llm_fire_reason, trigger_decision = should_fire_role_llm(
                    args,
                    llm_trigger,
                    llm_manager,
                    llm_obses,
                    cur_step,
                    last_llm_step,
                )
                if llm_fired:
                    last_llm_step = cur_step
                    try:
                        previous_stage = controller.current_stage
                        selector_output = stage_selector.select(cur_step, llm_obses)
                        confirmed_stage, switched = controller.observe(
                            selector_output.target_stage,
                            cur_step,
                        )
                        print(
                            f"[Episode {episode_idx + 1}] "
                            f"step={cur_step}: fire={llm_fire_reason} "
                            f"proposals={selector_output.proposals} "
                            f"-> target_stage={selector_output.target_stage} "
                            f"-> confirmed_stage={confirmed_stage} "
                            f"(switched={switched}, selector=independent_consensus) "
                            f"tokens={selector_output.tokens} "
                            f"elapsed={selector_output.time_sec:.2f}s"
                        )
                        trace_path = write_llm_trace(
                            llm_trace_dir,
                            episode_idx=episode_idx,
                            step_idx=cur_step,
                            llm_manager=llm_manager,
                            selector_output=selector_output,
                            confirmed_stage=confirmed_stage,
                            switched=switched,
                            selector_mode="independent_consensus",
                            llm_fire_reason=llm_fire_reason,
                            trigger_decision=trigger_decision,
                        )
                        print(
                            f"[Episode {episode_idx + 1}] "
                            f"step={cur_step}: llm_trace={trace_path}"
                        )
                        if selector_output.reasoning:
                            print(
                                f"[Episode {episode_idx + 1}] "
                                f"step={cur_step}: proposal_reasoning="
                                f"{selector_output.reasoning}"
                            )
                        if selector_output.tokens >= 0:
                            print(
                                f"[Episode {episode_idx + 1}] "
                                f"step={cur_step}: consensus_llm_tokens="
                                f"{selector_output.tokens} "
                                f"consensus_llm_elapsed={selector_output.time_sec:.2f}s"
                            )
                        if switched:
                            llm_switches += 1
                            print(
                                f"[Episode {episode_idx + 1}] "
                                f"step={cur_step}: stage switch: "
                                f"{previous_stage} -> {confirmed_stage}"
                            )
                    except Exception as exc:
                        print(
                            f"[Episode {episode_idx + 1}] "
                            f"step={cur_step}: consensus LLM failed, keep stage="
                            f"{controller.current_stage} (fire={llm_fire_reason}, "
                            f"error={type(exc).__name__}: {exc})"
                        )

                if runner.manual_render:
                    env.render()
                if writer is not None:
                    frame = capture_frame(env)
                    if frame is not None:
                        writer.append_data(frame)

                if done:
                    print(
                        f"[Episode {episode_idx + 1}] done at step={step_idx + 1}, "
                        f"reward={episode_reward:.2f}"
                    )
                    break
            else:
                print(
                    f"[Episode {episode_idx + 1}] "
                    f"reached max_cycles={args.max_cycles}, "
                    f"reward={episode_reward:.2f}"
                )
            results.append(
                ConsensusEpisodeSummary(
                    episode_idx=episode_idx,
                    reward=episode_reward,
                    steps_survived=steps_survived,
                    final_stage=controller.current_stage,
                    llm_switches=llm_switches,
                    ltsr=int(steps_survived >= args.max_cycles),
                    sr=int(
                        steps_survived >= args.max_cycles
                        and not angle_violation
                        and not fallen
                        and not game_over
                    ),
                    package_dx=float(root_env.package.position.x) - package_x_start,
                    max_abs_package_angle_deg=max_abs_angle_deg,
                    angle_below_5deg_steps=angle_below_threshold_counts,
                )
            )
        finally:
            if writer is not None:
                writer.close()
                print(f"[Episode {episode_idx + 1}] video saved: {episode_video_path}")



    return results


def write_consensus_summary(
    output_dir: Path,
    args: argparse.Namespace,
    results: list[ConsensusEpisodeSummary],
) -> Path:
    if not results:
        raise RuntimeError("共识 rollout 没有产生 episode 结果")

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    def mean(values: list[float | int]) -> float:
        return float(np.mean(values))

    summary = {
        "method": f"llm_consensus__{args.consensus_llm_model or args.llm_model}",
        "family": "llm_consensus",
        "algo": args.algo,
        "checkpoint": str(args.balanced_checkpoint),
        "llm_model": args.consensus_llm_model or args.llm_model,
        "llm_base_url": args.consensus_llm_base_url or args.llm_base_url,
        "episodes": len(results),
        "sr_rate": mean([item.sr for item in results]),
        "ltsr_rate": mean([item.ltsr for item in results]),
        "mean_reward": mean([item.reward for item in results]),
        "mean_steps": mean([item.steps_survived for item in results]),
        "mean_package_dx": mean([item.package_dx for item in results]),
        "mean_max_abs_package_angle_deg": mean([item.max_abs_package_angle_deg for item in results]),
        "mean_llm_switches": mean([item.llm_switches for item in results]),
        **{
            f"survival_at_{horizon}": mean(
                [int(item.steps_survived >= horizon) for item in results]
            )
            for horizon in SURVIVAL_HORIZONS
        },
        **{
            f"angle_stable_ratio_at_{horizon}_5deg": mean(
                [item.angle_below_5deg_steps[horizon] / horizon for item in results]
            )
            for horizon in SURVIVAL_HORIZONS
        },
        "episodes_detail": [
            {
                "episode": item.episode_idx + 1,
                "reward": item.reward,
                "steps_survived": item.steps_survived,
                "final_stage": item.final_stage,
                "llm_switches": item.llm_switches,
            }
            for item in results
        ],
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary_path


def main() -> None:
    args = parse_args()
    setup_llm_env(args.llm_model, args.llm_base_url)

    baseline_dir = resolve_checkpoint_dir(args.balanced_checkpoint)
    single_dir = resolve_checkpoint_dir(args.redistribution_checkpoint)
    double_dir = resolve_checkpoint_dir(args.stabilization_checkpoint)

    baseline_cfg = load_checkpoint_config(baseline_dir)
    single_cfg = load_checkpoint_config(single_dir)
    double_cfg = load_checkpoint_config(double_dir)
    env_args = build_env_args(args)
    episode_video_paths = resolve_episode_video_paths(args)
    stage_switch_log_path = resolve_stage_switch_log_path(args, episode_video_paths)
    os.environ.setdefault("STAGE_SWITCH_LLM_LOG_PATH", str(stage_switch_log_path))
    llm_trace_dir = resolve_llm_trace_dir(args, episode_video_paths)
    os.environ.setdefault("LLM_TRACE_DIR", str(llm_trace_dir))

    print("checkpoint paths:")
    print(f"  balanced: {baseline_dir}")
    print(f"  redistribution  : {single_dir}")
    print(f"  stabilization  : {double_dir}")

    runner = create_primary_runner(
        args,
        baseline_cfg["algo_args"],
        env_args,
        baseline_dir,
    )
    try:
        policies = {
            "balanced": PolicyBundle(
                name="balanced",
                actor=runner.actor,
                recurrent_n=runner.recurrent_n,
                rnn_hidden_size=runner.rnn_hidden_size,
            ),
            "redistribution": build_policy_bundle(
                name="redistribution",
                algo=args.algo,
                models_dir=single_dir,
                raw_cfg=single_cfg,
                obs_spaces=runner.envs.observation_space,
                act_spaces=runner.envs.action_space,
                num_agents=runner.num_agents,
                device=runner.device,
            ),
            "stabilization": build_policy_bundle(
                name="stabilization",
                algo=args.algo,
                models_dir=double_dir,
                raw_cfg=double_cfg,
                obs_spaces=runner.envs.observation_space,
                act_spaces=runner.envs.action_space,
                num_agents=runner.num_agents,
                device=runner.device,
            ),
        }
        llm_manager = build_llm_manager(runner.envs)
        stage_selector = IndependentMWConsensusScheduler(
            build_consensus_llm_config(args), llm_manager
        )
        results = rollout(
            runner,
            policies,
            llm_manager,
            stage_selector,
            args,
            episode_video_paths,
            llm_trace_dir,
        )
        print(f"consensus summary: {write_consensus_summary(llm_trace_dir.parent, args, results)}")
    finally:
        runner.close()


if __name__ == "__main__":
    main()
