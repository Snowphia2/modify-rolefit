#!/usr/bin/env python
"""MultiWalker 单 agent 规则策略切换 rollout。

复用 ``mw_stage_switched_rollout`` 的环境、checkpoint 和视频流程，唯一的
行为差异是策略映射按 agent 维护：故障 agent 切换策略，未受影响的 agent
继续使用 balanced 策略。

默认规则：

* 没有活动故障：所有 agent 使用 ``balanced``；
* 一个 agent 故障：该 agent 使用 ``redistribution``；
* 两个 agent 同时故障：受影响 agent 使用 ``stabilization``。

运行示例：

    uv run python script-2609/mw_agent_level_policy_switched_rollout.py --episodes 1
    uv run python script-2609/mw_agent_level_policy_switched_rollout.py --pair 0,1 --no-save-video
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from output_paths import dated_output
from typing import Any

import numpy as np

# 直接运行脚本时补入仓库根目录，以便复用旧 scripts 包中的 rollout 模块。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.mw import mw_stage_switched_rollout as base

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BALANCED_CHECKPOINT = (
    REPO_ROOT
    / "sources/new_arch/results/260706/1734/33-644-pettingzoo_mw/train/result/models"
)
DEFAULT_REDISTRIBUTION_CHECKPOINT = (
    REPO_ROOT
    / "sources/new_arch/results/260702/1944/49-166-pettingzoo_mw/train/result/models"
)
DEFAULT_STABILIZATION_CHECKPOINT = (
    REPO_ROOT
    / "sources/new_arch/results/260704/1808/28-166-pettingzoo_mw/train/result/models"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MultiWalker 单 agent 故障驱动策略切换 rollout"
    )
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--algo", default="mappo")
    parser.add_argument(
        "--balanced-checkpoint", type=Path, default=DEFAULT_BALANCED_CHECKPOINT
    )
    parser.add_argument(
        "--redistribution-checkpoint",
        type=Path,
        default=DEFAULT_REDISTRIBUTION_CHECKPOINT,
    )
    parser.add_argument(
        "--stabilization-checkpoint",
        type=Path,
        default=DEFAULT_STABILIZATION_CHECKPOINT,
    )
    parser.add_argument(
        "--pair",
        default="0,1",
        help="故障 pair，建议显式指定，例如 0,1；随机 pair 不适合策略映射复现",
    )
    parser.add_argument("--max-cycles", type=int, default=1000)
    parser.add_argument("--primary-start", type=int, default=250)
    parser.add_argument("--primary-end", type=int, default=800)
    parser.add_argument("--secondary-start", type=int, default=500)
    parser.add_argument("--secondary-end", type=int, default=700)
    parser.add_argument("--primary-reduction", type=float, default=0.2)
    parser.add_argument("--secondary-reduction", type=float, default=0.45)
    parser.add_argument("--terrain-roughness", type=float, default=1.5)
    parser.add_argument("--video-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--result-path",
        type=Path,
        default=None,
        help="结果 JSON 路径；默认写入 output-dir 或当前日期结果目录",
    )
    parser.add_argument("--no-save-video", action="store_true")
    return parser.parse_args()


def active_fault_agents(step_idx: int, args: argparse.Namespace) -> set[int]:
    """返回当前 step 仍处于故障窗口内的 agent。"""
    pair = base.parse_pair(args.pair)
    if pair is None:
        raise ValueError(
            "单 agent 策略切换需要固定故障 pair，请使用 --pair 0,1 这类显式配置"
        )
    primary, secondary = pair
    active: set[int] = set()
    if args.primary_start <= step_idx < args.primary_end:
        active.add(primary)
    if args.secondary_start <= step_idx < args.secondary_end:
        active.add(secondary)
    return active


def target_policy(agent_id: int, step_idx: int, args: argparse.Namespace) -> str:
    """按局部故障规则为单个 agent 选择策略。"""
    affected = active_fault_agents(step_idx, args)
    if agent_id not in affected:
        return "balanced"
    return "redistribution" if len(affected) == 1 else "stabilization"


def reset_policy_runtime_for_agent(
    runtime: dict[str, dict[str, np.ndarray]],
    policy_name: str,
    agent_id: int,
) -> None:
    """切换到新策略时清除该 agent 的 RNN 状态，避免混入旧策略记忆。"""
    runtime[policy_name]["rnn_states"][:, agent_id] = 0.0
    runtime[policy_name]["masks"][:, agent_id] = 1.0


def print_episode_header(ep_idx: int, args: argparse.Namespace) -> None:
    print(f"\n===== Episode {ep_idx + 1}/{args.episodes} =====")
    print(
        "agent-level rule: unaffected=balanced, one active fault="
        "redistribution, two active faults=stabilization"
    )
    print(
        "fault window: "
        f"primary={args.primary_reduction:.2f}@"
        f"[{args.primary_start},{args.primary_end}) "
        f"secondary={args.secondary_reduction:.2f}@"
        f"[{args.secondary_start},{args.secondary_end}) pair={args.pair}"
    )


def rollout(
    runner: Any,
    policies: dict[str, base.PolicyBundle],
    args: argparse.Namespace,
    episode_video_paths: list[Path] | None,
) -> list[dict[str, Any]]:
    env = runner.envs
    num_agents = runner.num_agents
    env_num = runner.env_num
    assert env_num == 1, "当前脚本只支持单 render env"

    if episode_video_paths is not None:
        print("video outputs:")
        for path in episode_video_paths:
            print(f"  {path}")

    results: list[dict[str, Any]] = []
    for episode_idx in range(args.episodes):
        print_episode_header(episode_idx, args)
        writer = None
        episode_video_path = None
        if episode_video_paths is not None:
            episode_video_path = episode_video_paths[episode_idx]
            episode_video_path.parent.mkdir(parents=True, exist_ok=True)
            writer = base.imageio.get_writer(
                str(episode_video_path),
                fps=base.VIDEO_FPS,
                codec="libx264",
                quality=8,
            )

        try:
            obs, _, available_actions = env.reset()
            if runner.manual_expand_dims:
                obs = np.expand_dims(np.asarray(obs), axis=0)
                if available_actions is not None:
                    available_actions = np.expand_dims(
                        np.asarray(available_actions), axis=0
                    )

            runtime = {
                name: {
                    "rnn_states": reset_runtime[0],
                    "masks": reset_runtime[1],
                }
                for name, policy in policies.items()
                for reset_runtime in [policy.reset_runtime(env_num, num_agents)]
            }
            assigned = ["balanced"] * num_agents
            episode_reward = 0.0
            switch_events: list[dict[str, Any]] = []

            if runner.manual_render:
                env.render()
            if writer is not None:
                frame = base.capture_frame(env)
                if frame is not None:
                    writer.append_data(frame)

            for step_idx in range(args.max_cycles):
                for agent_id in range(num_agents):
                    new_policy = target_policy(agent_id, step_idx, args)
                    if new_policy == assigned[agent_id]:
                        continue
                    old_policy = assigned[agent_id]
                    assigned[agent_id] = new_policy
                    reset_policy_runtime_for_agent(runtime, new_policy, agent_id)
                    print(
                        f"[Episode {episode_idx + 1}] step={step_idx}: "
                        f"agent={agent_id} {old_policy} -> {new_policy}"
                    )
                    switch_events.append(
                        {
                            "step": step_idx,
                            "agent_id": agent_id,
                            "from": old_policy,
                            "to": new_policy,
                        }
                    )

                actions_collector = []
                for agent_id, policy_name in enumerate(assigned):
                    bundle = policies[policy_name]
                    policy_runtime = runtime[policy_name]
                    action, next_rnn_state = bundle.actor[agent_id].act(
                        obs[:, agent_id],
                        policy_runtime["rnn_states"][:, agent_id],
                        policy_runtime["masks"][:, agent_id],
                        available_actions[:, agent_id]
                        if available_actions is not None
                        and available_actions[0] is not None
                        else None,
                        deterministic=True,
                    )
                    policy_runtime["rnn_states"][:, agent_id] = base._t2n(
                        next_rnn_state
                    )
                    actions_collector.append(base._t2n(action))

                actions = np.asarray(actions_collector).transpose(1, 0, 2)
                if runner.manual_expand_dims:
                    next_obs, _, rewards, dones, _, next_available_actions = env.step(
                        actions[0]
                    )
                    reward_value = float(np.asarray(rewards[0][0]).reshape(-1)[0])
                    done = bool(dones[0])
                    next_obs = np.expand_dims(np.asarray(next_obs), axis=0)
                    if next_available_actions is not None:
                        next_available_actions = np.expand_dims(
                            np.asarray(next_available_actions), axis=0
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
                    frame = base.capture_frame(env)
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
                    f"[Episode {episode_idx + 1}] reached max_cycles="
                    f"{args.max_cycles}, reward={episode_reward:.2f}"
                )
            results.append(
                {
                    "episode_idx": episode_idx,
                    "steps_survived": step_idx + 1,
                    "episode_reward": episode_reward,
                    "switch_count": len(switch_events),
                    "switch_events": switch_events,
                    "final_policy_by_agent": assigned,
                }
            )
        finally:
            if writer is not None:
                writer.close()
                print(f"[Episode {episode_idx + 1}] video saved: {episode_video_path}")
    return results


def write_results(path: Path, args: argparse.Namespace, results: list[dict[str, Any]]) -> None:
    """写入可与全局切换结果对照的轻量 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "method": "agent_level_rule_switched",
        "config": {
            "episodes": args.episodes,
            "seed": args.seed,
            "pair": args.pair,
            "max_cycles": args.max_cycles,
            "primary_window": [args.primary_start, args.primary_end],
            "secondary_window": [args.secondary_start, args.secondary_end],
        },
        "episodes": results,
        "mean_reward": float(np.mean([item["episode_reward"] for item in results]))
        if results
        else 0.0,
        "mean_steps_survived": float(
            np.mean([item["steps_survived"] for item in results])
        )
        if results
        else 0.0,
        "total_switches": sum(item["switch_count"] for item in results),
    }
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"results saved: {path}")


def main() -> None:
    args = parse_args()
    balanced_dir = base.resolve_checkpoint_dir(args.balanced_checkpoint)
    redistribution_dir = base.resolve_checkpoint_dir(args.redistribution_checkpoint)
    stabilization_dir = base.resolve_checkpoint_dir(args.stabilization_checkpoint)
    balanced_cfg = base.load_checkpoint_config(balanced_dir)
    redistribution_cfg = base.load_checkpoint_config(redistribution_dir)
    stabilization_cfg = base.load_checkpoint_config(stabilization_dir)
    env_args = base.build_env_args(args)
    episode_video_paths = base.resolve_episode_video_paths(args)

    runner = base.create_primary_runner(args, balanced_cfg["algo_args"], env_args, balanced_dir)
    try:
        policies = {
            "balanced": base.build_policy_bundle(
                "balanced",
                args.algo,
                balanced_dir,
                balanced_cfg,
                runner.envs.observation_space,
                runner.envs.action_space,
                runner.num_agents,
                runner.device,
            ),
            "redistribution": base.build_policy_bundle(
                "redistribution",
                args.algo,
                redistribution_dir,
                redistribution_cfg,
                runner.envs.observation_space,
                runner.envs.action_space,
                runner.num_agents,
                runner.device,
            ),
            "stabilization": base.build_policy_bundle(
                "stabilization",
                args.algo,
                stabilization_dir,
                stabilization_cfg,
                runner.envs.observation_space,
                runner.envs.action_space,
                runner.num_agents,
                runner.device,
            ),
        }
        results = rollout(runner, policies, args, episode_video_paths)
        result_path = args.result_path
        if result_path is None:
            output_dir = args.output_dir or dated_output("mw_agent_level_policy_switched_rollout")
            result_path = output_dir / "summary.json"
        write_results(result_path, args, results)
    finally:
        runner.close()


if __name__ == "__main__":
    main()
