#!/usr/bin/env python
"""
================================================================
MultiWalker LLM Role Rollout —— 执行入口
================================================================
加载已训练的 MultiWalker MAPPO checkpoint，用 PettingZooMWLLMEnv
跑 rollout。执行过程中，每 llm_frequency 步对每个 walker 并行调一次
LLM，给该 walker 打"角色"标签（稳定/风险/恢复/源头），结果通过 env
内部的 print 输出到终端，并写入每步 info['llm_role'/'llm_token_usage'/
'llm_time_usage']。

设计取舍：
- 训练用 PettingZooMWEnv（裸），执行才用 PettingZooMWLLMEnv
- 二者 obs/action space 一致，checkpoint 完全通用
- 本脚本不参与训练，只负责"加载 + 推理 + 触发 LLM"

跑法：
    export OPENAI_API_KEY=sk-你的key
    uv run --no-sync python scripts/mw/mw_llm_role_rollout.py \\
        --checkpoint mmarl_models/<某个 mw checkpoint> \\
        --episodes 1

依赖：
    .env 或 export OPENAI_API_KEY；脚本顶部 DEFAULT_LLM_* 可改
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
DEFAULT_LLM_MODEL = "gpt-5.4"
DEFAULT_LLM_BASE_URL = "https://api.gpt.ge/v1"


# ════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="加载 MW checkpoint，跑 PettingZooMWLLMEnv，触发 LLM 角色分类",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
        help="checkpoint 目录（含 config.json 和 models/actor_agent*.pt）",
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
    p.add_argument(
        "--flat-terrain",
        action="store_true",
        help="强制地形为完全平地。等价于 --flat-prefix-steps 1500 不带坡。",
    )
    p.add_argument(
        "--flat-prefix-steps",
        type=int,
        default=0,
        help="先来 N 个 terrain 步的平地（每步约 0.47 米），然后接坡。"
        "需配合 --uphill-slope 或 --downhill-slope 使用。",
    )
    p.add_argument(
        "--uphill-slope",
        type=float,
        default=None,
        help="平地之后接持续上坡的角度（度）。如 5 = 5° 缓坡。",
    )
    p.add_argument(
        "--downhill-slope",
        type=float,
        default=None,
        help="平地之后接持续下坡的角度（度）。与 --uphill-slope 互斥。",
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

    exp_name = cli.run_name or f"mw_llm_role_{datetime.now():%Y%m%d_%H%M%S}"
    args = {
        # ⚡ 关键 swap：训练时是 "pettingzoo_mw"，执行换成 "pettingzoo_mw_llm"
        "env": "pettingzoo_mw_llm",
        "algo": cli.algo,
        "exp_name": exp_name,
    }

    algo_args["render"]["use_render"] = True
    algo_args["render"]["render_episodes"] = cli.episodes
    algo_args["render"]["n_render_threads"] = 1
    algo_args["train"]["model_dir"] = str(models_dir)
    algo_args["seed"]["seed"] = cli.seed
    algo_args["seed"]["seed_specify"] = True

    # ────────────────────────────────────────────────────────────
    # 地形配置：注入 terrain_config（_env_custom 内置支持）
    # 段落 length 单位是 terrain 步，每步约 0.47 米
    # ────────────────────────────────────────────────────────────
    if cli.uphill_slope is not None and cli.downhill_slope is not None:
        sys.exit("--uphill-slope 和 --downhill-slope 互斥")
    if cli.flat_terrain and (cli.uphill_slope is not None or cli.downhill_slope is not None):
        sys.exit("--flat-terrain 与 --uphill/downhill-slope 互斥")

    terrain_config: list[dict] = []
    if cli.flat_terrain:
        terrain_config = [{"type": "flat", "length": 1500}]
    elif cli.uphill_slope is not None or cli.downhill_slope is not None:
        if cli.flat_prefix_steps > 0:
            terrain_config.append({"type": "flat", "length": cli.flat_prefix_steps})
        if cli.uphill_slope is not None:
            terrain_config.append({"type": "up", "length": 1500, "angle": cli.uphill_slope})
        else:
            terrain_config.append({"type": "down", "length": 1500, "angle": cli.downhill_slope})

    if terrain_config:
        env_args["terrain_config"] = terrain_config
        print(f"      terrain_config : {terrain_config}")

    print(
        f"[2/3] env=pettingzoo_mw_llm  algo={cli.algo}  "
        f"episodes={cli.episodes}"
    )
    print(f"      exp_name={exp_name}")

    runner_cls = RUNNER_REGISTRY[cli.algo]
    runner = runner_cls(args, algo_args, env_args)
    runner.restore()

    print("[3/3] start rollout ... ")
    print("      （LLM 角色每 llm_frequency 步打印一次，看下方 [mw_llm_role] 行）")
    print("─" * 60)
    runner.render()
    runner.close()
    print("─" * 60)
    print("done")


if __name__ == "__main__":
    main()
