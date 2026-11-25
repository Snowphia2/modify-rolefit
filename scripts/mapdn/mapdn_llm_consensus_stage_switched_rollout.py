#!/usr/bin/env python
"""MAPDN 独立节点 LLM 提案、多数投票的三策略 rollout。"""
from __future__ import annotations
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from harl.common.llm_role import LLMConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from harl.envs.mapdn_llm.consensus import IndependentMapdnConsensusScheduler  # noqa: E402
from scripts.mapdn import mapdn_llm_stage_switched_rollout as base  # noqa: E402


def main() -> None:
    args = base.parse_args()
    base.setup_llm_env(args.llm_model, args.llm_base_url)
    fire_steps = base.parse_fire_steps(args.llm_fire_steps)
    output_dir = base.resolve_output_dir(args)
    trace_dir = output_dir / "llm_traces"
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_dir = base.resolve_checkpoint_dir(args.balanced_checkpoint)
    single_dir = base.resolve_checkpoint_dir(args.redistribution_checkpoint)
    double_dir = base.resolve_checkpoint_dir(args.stabilization_checkpoint)
    baseline_raw, single_raw, double_raw = (
        base.load_checkpoint_config(path)
        for path in (baseline_dir, single_dir, double_dir)
    )
    runner = base.build_primary_runner(args, baseline_dir, output_dir)
    envs = base.get_eval_envs(runner)
    manager, parent = base.build_llm_manager(envs)
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY 未设置")
    scheduler = IndependentMapdnConsensusScheduler(LLMConfig(model=args.stage_switch_llm_model or args.llm_model, api_key=api_key, base_url=args.stage_switch_llm_base_url or args.llm_base_url), manager)
    policies = base.init_policies(
        args, runner, baseline_raw, single_raw, double_raw, baseline_dir, single_dir, double_dir
    )
    summaries = []
    try:
        for episode_idx in range(args.episodes):
            obs, _, available = envs.reset()
            runtimes = {name: bundle.reset_runtime(int(obs.shape[0]), runner.num_agents) for name, bundle in policies.items()}
            controller = base.StageController(args.initial_stage, max(args.min_stage_hold_steps, 0))
            reward = switches = steps = 0
            for _ in range(args.max_cycles):
                step = parent.cur_step
                if step in fire_steps:
                    output = scheduler.select(step, base.extract_llm_obses(obs))
                    confirmed, switched = controller.observe(output.target_stage, step)
                    switches += int(switched)
                    trace_dir.mkdir(parents=True, exist_ok=True)
                    (trace_dir / f"episode_{episode_idx + 1:02d}_step_{step:04d}.json").write_text(json.dumps({"episode":episode_idx+1,"step":step,"selector_mode":"independent_consensus","consensus_llm":asdict(output),"controller":{"confirmed_stage":confirmed,"switched":switched}}, ensure_ascii=False, indent=2), encoding="utf-8")
                actions = base.run_policy_step(policies[controller.current_stage], runtimes[controller.current_stage], obs, available)
                obs, available, step_reward, done, _ = base.step_env(envs, actions)
                reward += step_reward
                steps += 1
                if done:
                    break
            summaries.append(base.EpisodeSummary(episode_idx, steps, reward, controller.current_stage, switches))
    finally:
        if hasattr(envs, "close"):
            envs.close()
        runner.close()
    (output_dir / "summary.json").write_text(json.dumps({"method":"llm_consensus","fire_steps":fire_steps,"episodes":[asdict(x) for x in summaries]}, ensure_ascii=False, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
