#!/usr/bin/env python
"""SUMO：独立节点 LLM 提案、多数投票、即时策略切换 rollout。"""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
import sys
from typing import Any

import numpy as np
from harl.common.llm_role import LLMConfig
from harl.envs.sumo_llm.consensus import IndependentSumoConsensusScheduler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.sumo import sumo_llm_stage_switched_rollout as base
from scripts.sumo.sumo_stage_switch_common import EpisodeResult, collect_network_stats, extract_llm_obses, summarize


def parse_args() -> Any:
    """复用既有 SUMO rollout 的全部环境与 checkpoint 参数。"""
    args = base.parse_args()
    args.method = "llm_consensus"
    return args


def build_consensus_llm_config(args: Any) -> LLMConfig:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY 未设置，无法初始化 SUMO 共识 LLM")
    return LLMConfig(
        model=args.stage_switch_llm_model or args.llm_model,
        api_key=api_key,
        base_url=args.stage_switch_llm_base_url or args.llm_base_url,
    )


def write_consensus_trace(
    trace_dir: Path,
    episode_idx: int,
    step_idx: int,
    output: Any,
    confirmed_stage: str,
    switched: bool,
) -> None:
    trace_dir.mkdir(parents=True, exist_ok=True)
    proposals = getattr(output, "proposals", {})
    payload = {
        "episode": episode_idx + 1,
        "step": step_idx,
        "selector_mode": "independent_consensus",
        "consensus_llm": {
            "target_stage": output.target_stage,
            "proposals": proposals,
            "votes": {stage: list(proposals.values()).count(stage) for stage in ("balanced", "redistribution", "stabilization")},
            "tokens": output.tokens,
            "time_sec": output.time_sec,
            "prompt": output.prompt,
            "response_raw": output.response_raw,
            "reasoning": output.reasoning,
        },
        "controller": {"confirmed_stage": confirmed_stage, "switched": switched},
    }
    (trace_dir / f"episode_{episode_idx + 1:02d}_step_{step_idx:04d}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def rollout(runner: Any, policies: dict[str, Any], args: Any, output_dir: Path) -> base.RolloutSummary:
    env = base.get_active_env(runner)
    trace_dir = base.resolve_llm_trace_dir(output_dir)
    manager = base.build_llm_manager(env)
    scheduler = IndependentSumoConsensusScheduler(build_consensus_llm_config(args), manager)
    results: list[EpisodeResult] = []

    for episode_idx in range(args.episodes):
        obs, _, available_actions = env.reset()
        if runner.manual_expand_dims:
            obs = np.expand_dims(np.array(obs), axis=0)
            if available_actions is not None:
                available_actions = np.expand_dims(np.array(available_actions), axis=0)
        runtime = {
            name: {"rnn_states": reset[0], "masks": reset[1]}
            for name, policy in policies.items()
            for reset in [policy.reset_runtime(base.get_active_env_num(runner), runner.num_agents)]
        }
        controller = base.StageController(args.initial_stage, max(args.min_stage_hold_steps, 0))
        base.set_confirmed_stage(env, controller.current_stage)
        current_stage = controller.current_stage
        reward = 0.0
        switches = 0
        max_queue = max_density = final_queue = final_density = 0.0

        for step_idx in range(args.max_cycles):
            if base.should_fire_role_llm(args, step_idx):
                try:
                    output = scheduler.select(step_idx, extract_llm_obses(obs))
                except Exception as exc:
                    trace_dir.mkdir(parents=True, exist_ok=True)
                    (trace_dir / f"episode_{episode_idx + 1:02d}_step_{step_idx:04d}_failed.json").write_text(
                        json.dumps({"episode": episode_idx + 1, "step": step_idx, "error": str(exc)}, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    print(f"[SUMO consensus] step={step_idx}: {exc}; keep {current_stage}")
                    output = None
                if output is not None:
                    confirmed_stage, switched = controller.observe(output.target_stage, step_idx)
                    base.set_target_stage(env, output.target_stage, output)
                    base.set_confirmed_stage(env, confirmed_stage)
                    current_stage = confirmed_stage
                    switches += int(switched)
                    write_consensus_trace(trace_dir, episode_idx, step_idx, output, confirmed_stage, switched)
                    print(f"[SUMO consensus] episode={episode_idx + 1} step={step_idx} proposals={output.proposals} -> {confirmed_stage}")

            obs, available_actions, step_reward, done, _ = base.step_with_policy_name(
                runner, policies, runtime, obs, available_actions, current_stage
            )
            reward += step_reward
            stats = collect_network_stats(env)
            final_queue, final_density = stats["mean_queue"], stats["mean_density"]
            max_queue, max_density = max(max_queue, final_queue), max(max_density, final_density)
            if done:
                steps = step_idx + 1
                break
        else:
            steps = args.max_cycles

        results.append(EpisodeResult(
            method=args.method, episode_idx=episode_idx, seed=args.seed, steps_survived=steps,
            episode_reward=reward, stage_switches=switches, final_stage=current_stage,
            max_problem_nodes=0, max_mean_queue=max_queue, max_mean_density=max_density,
            final_mean_queue=final_queue, final_mean_density=final_density,
        ))

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = asdict(summarize(args.method, results))
    (output_dir / "summary.json").write_text(json.dumps({"config": vars(args), "episodes": [asdict(item) for item in results], "summary": summary}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return base.RolloutSummary(args.method, str(output_dir), len(results), summary)


def main() -> None:
    args = parse_args()
    base.setup_llm_env(args.llm_model, args.llm_base_url)
    baseline_dir = base.resolve_checkpoint_dir(args.balanced_checkpoint)
    single_dir = base.resolve_optional_checkpoint(args.redistribution_checkpoint, base.REDISTRIBUTION_STAGE_CHECKPOINT)
    double_dir = base.resolve_optional_checkpoint(args.stabilization_checkpoint, base.STABILIZATION_STAGE_CHECKPOINT)
    baseline_cfg = base.load_checkpoint_config(baseline_dir)
    single_cfg = base.load_checkpoint_config(single_dir)
    double_cfg = base.load_checkpoint_config(double_dir)
    output_dir = base.resolve_output_dir(args.output_dir, "sumo_llm_consensus")
    os.environ.setdefault("LLM_TRACE_DIR", str(base.resolve_llm_trace_dir(output_dir)))
    harl_cfg = base.build_eval_harl_config(args, baseline_dir, exp_name="sumo_llm_consensus_rollout")
    runner = base.create_primary_runner(args, baseline_cfg["algo_args"], harl_cfg["env_args"], baseline_dir, env_name=harl_cfg["args"]["env"], exp_name="sumo_llm_consensus_rollout", run_mode="eval", eval_threads=1)
    try:
        policies = base.init_policies(runner, args, single_cfg, double_cfg, single_dir, double_dir)
        summary = rollout(runner, policies, args, output_dir)
    finally:
        runner.close()
    print(f"rollout outputs: {summary.output_dir}")


if __name__ == "__main__":
    main()
