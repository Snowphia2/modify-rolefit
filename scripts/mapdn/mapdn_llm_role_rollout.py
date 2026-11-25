#!/usr/bin/env python
"""
================================================================
MAPDN LLM Role Rollout —— 执行入口
================================================================
加载已训练的 MAPDN MAPPO checkpoint，用 MapdnLLMEnv 跑 rollout。
执行过程中，每 llm_frequency 步对每个电力子区域节点（zone/sgen）
并行调一次 LLM，给该节点打"角色"标签（稳定/风险/恢复/源头），
结果通过 env 内部的 print 输出到终端，并写入每步 info。

设计取舍：
- 训练用 MapdnHARLEnv（裸），执行才用 MapdnLLMEnv
- 二者 obs/action space 一致，checkpoint 完全通用
- 本脚本不参与训练，只负责"加载 + 推理 + 触发 LLM"

跑法：
    export OPENAI_API_KEY=sk-你的key
    uv run --no-sync python scripts/mapdn/mapdn_llm_role_rollout.py \\
        --checkpoint mmarl_models/mapdn_baseline_raw \\
        --episodes 1
================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path

from harl.runners import RUNNER_REGISTRY


# ════════════════════════════════════════════════════════════════
# 【LLM 配置区】—— 换模型/换代理改下面两行即可
# ════════════════════════════════════════════════════════════════
DEFAULT_LLM_MODEL = "gpt-4o-mini"
DEFAULT_LLM_BASE_URL = "https://api.gpt.ge/v1"


# ════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="加载 MAPDN checkpoint，跑 MapdnLLMEnv，触发 LLM 角色分类",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
        help="checkpoint 目录（含 config.json 和 models/actor_agent*.pt）；"
        "例：mmarl_models/mapdn_baseline_raw",
    )
    p.add_argument("--episodes", type=int, default=1, help="跑多少个 episode")
    p.add_argument(
        "--algo",
        default="mappo",
        help="算法（要和 checkpoint 训练时一致；RUNNER_REGISTRY 里的 key）",
    )
    p.add_argument("--seed", type=int, default=1, help="随机种子")
    p.add_argument("--run-name", default=None, help="实验名（仅作日志标识）")
    p.add_argument(
        "--llm-model",
        default=DEFAULT_LLM_MODEL,
        help="LLM 模型名；覆盖脚本顶部 DEFAULT_LLM_MODEL",
    )
    p.add_argument(
        "--llm-base-url",
        default=DEFAULT_LLM_BASE_URL,
        help="LLM API 端点；覆盖脚本顶部 DEFAULT_LLM_BASE_URL",
    )
    return p.parse_args()


def setup_llm_env(model: str, base_url: str) -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        print(
            "[ERROR] 缺少 OPENAI_API_KEY。请先 export，例如：\n"
            "    export OPENAI_API_KEY=sk-你的真实key",
            file=sys.stderr,
        )
        sys.exit(2)
    os.environ["OPENAI_MODEL"] = model
    os.environ["OPENAI_BASE_URL"] = base_url
    print(f"      llm_model    : {model}")
    print(f"      llm_base_url : {base_url}")


def resolve_paths(ckpt: Path) -> tuple[Path, Path]:
    if not ckpt.exists():
        raise FileNotFoundError(f"checkpoint 不存在: {ckpt}")
    cfg = ckpt / "config.json"
    models = ckpt / "models"
    if cfg.exists() and models.exists():
        return cfg, models
    cfg_alt = ckpt.parent / "config.json"
    if cfg_alt.exists():
        return cfg_alt, ckpt
    raise FileNotFoundError(
        "找不到 config.json 或 models/。请传 checkpoint 根目录"
    )


# ════════════════════════════════════════════════════════════════
# 主流程
# ════════════════════════════════════════════════════════════════
def main() -> None:
    cli = parse_args()
    cfg_json, models_dir = resolve_paths(cli.checkpoint)
    print(f"[1/3] config.json : {cfg_json}")
    print(f"      models/     : {models_dir}")
    setup_llm_env(cli.llm_model, cli.llm_base_url)

    raw = json.loads(cfg_json.read_text())
    algo_args = deepcopy(raw["algo_args"])
    env_args = deepcopy(raw["env_args"])

    exp_name = cli.run_name or f"mapdn_llm_role_{datetime.now():%Y%m%d_%H%M%S}"
    args = {
        # ⚡ 关键 swap：训练时是 "mapdn"，执行换成 "mapdn_llm"
        "env": "mapdn_llm",
        "algo": cli.algo,
        "exp_name": exp_name,
    }

    algo_args["render"]["use_render"] = True
    algo_args["render"]["render_episodes"] = cli.episodes
    algo_args["render"]["n_render_threads"] = 1
    algo_args["train"]["model_dir"] = str(models_dir)
    algo_args["seed"]["seed"] = cli.seed
    algo_args["seed"]["seed_specify"] = True

    print(
        f"[2/3] env=mapdn_llm  algo={cli.algo}  "
        f"episodes={cli.episodes}"
    )
    print(f"      exp_name={exp_name}")

    runner_cls = RUNNER_REGISTRY[cli.algo]
    runner = runner_cls(args, algo_args, env_args)
    runner.restore()

    print("[3/3] start rollout ... ")
    print("      （LLM 角色每 llm_frequency 步打印一次，看下方 [mapdn_llm_role] 行）")
    print("─" * 60)
    runner.render()
    runner.close()
    print("─" * 60)
    print("done")


if __name__ == "__main__":
    main()
