#!/usr/bin/env python
"""
================================================================
SUMO LLM Role Rollout —— 执行入口
================================================================
加载已训练的 SUMO MAPPO checkpoint，用 PettingZooSumoLLMEnv 跑 rollout。
执行过程中，每 llm_frequency 步对每个交通信号节点并行调一次 LLM，
给该节点打"角色"标签（稳定/风险/恢复/源头），结果通过 env 内部
的 print 输出到终端，并写入每步 info['llm_role'/'llm_token_usage'/
'llm_time_usage']。

设计取舍（Linus 实用主义）：
- 训练用 PettingZooSumoEnv（裸），执行才用 PettingZooSumoLLMEnv
- 二者 obs/action space 一致，checkpoint 完全通用
- 本脚本不参与训练，只负责"加载 + 推理 + 触发 LLM"

跑法：
    uv run --no-sync python scripts/sumo/sumo_llm_role_rollout.py \\
        --checkpoint mmarl_models/sumo_baseline_raw \\
        --episodes 1

依赖：
    .env 中需有 OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL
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
# 【LLM 配置区】—— 换模型/换代理改下面三行即可
# ════════════════════════════════════════════════════════════════
# 默认值；可被 CLI --llm-model / --llm-base-url 覆盖。
# api_key 不在这里，必须通过环境变量 OPENAI_API_KEY 提供（避免误入 git）。
#
# 参考：ARCHIVED/skill/0.run/ablations/2.various_llm_base/run.sh 里
# 上个项目用过的代理（key 已废弃）：
#   gpt-ge      : https://api.gpt.ge/v1
#   OpenRouter  : https://ai-proxy.chatwise.app/openrouter/api/v1
#   内网代理     : http://ssh.itechs.space:61318/api
# ════════════════════════════════════════════════════════════════
DEFAULT_LLM_MODEL = "gpt-4o-mini"
DEFAULT_LLM_BASE_URL = "https://api.gpt.ge/v1"



# ════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="加载 SUMO checkpoint，跑 PettingZooSumoLLMEnv，触发 LLM 角色分类",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
        help="checkpoint 目录（含 config.json 和 models/actor_agent*.pt）；"
        "例：mmarl_models/sumo_baseline_raw",
    )
    p.add_argument("--episodes", type=int, default=1, help="跑多少个 episode")
    p.add_argument(
        "--num-seconds", type=int, default=3000, help="每 episode 的 SUMO 仿真秒数"
    )
    p.add_argument(
        "--algo",
        default="mappo",
        help="算法（要和 checkpoint 训练时一致；RUNNER_REGISTRY 里的 key）",
    )
    p.add_argument("--seed", type=int, default=1, help="随机种子")
    p.add_argument("--run-name", default=None, help="实验名（仅作日志标识）")

    # ── LLM 配置（覆盖脚本顶部默认值） ──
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


# ════════════════════════════════════════════════════════════════
# LLM 凭据准备：把决定后的 model / base_url 注入环境变量
# ════════════════════════════════════════════════════════════════
def setup_llm_env(model: str, base_url: str) -> None:
    """设环境变量给 PettingZooSumoLLMEnv 内部的 LLMManager 读取。

    优先级：CLI > 脚本顶部默认值 > 已存在的环境变量。
    api_key 必须由用户预先 export OPENAI_API_KEY，否则给出明确提示。
    """
    if not os.environ.get("OPENAI_API_KEY"):
        print(
            "[ERROR] 缺少 OPENAI_API_KEY。请在跑脚本前 export，例如：\n"
            "    export OPENAI_API_KEY=sk-你的真实key\n"
            "    uv run --no-sync python scripts/sumo/sumo_llm_role_rollout.py ...\n"
            "或写到 .env（已在 .gitignore，安全）。",
            file=sys.stderr,
        )
        sys.exit(2)

    os.environ["OPENAI_MODEL"] = model
    os.environ["OPENAI_BASE_URL"] = base_url
    print(f"      llm_model    : {model}")
    print(f"      llm_base_url : {base_url}")


# ════════════════════════════════════════════════════════════════
# checkpoint 路径解析
# ════════════════════════════════════════════════════════════════
def resolve_paths(ckpt: Path) -> tuple[Path, Path]:
    """归一化 checkpoint 路径，返回 (config.json, models/) 二元组。

    支持两种入参：
    - 传 <root>：含 config.json 和 models/
    - 传 <root>/models：自动回上一层找 config.json
    """
    if not ckpt.exists():
        raise FileNotFoundError(f"checkpoint 不存在: {ckpt}")

    cfg = ckpt / "config.json"
    models = ckpt / "models"
    if cfg.exists() and models.exists():
        return cfg, models

    # 兼容：用户给的是 models/
    cfg_alt = ckpt.parent / "config.json"
    if cfg_alt.exists():
        return cfg_alt, ckpt

    raise FileNotFoundError(
        "找不到 config.json 或 models/。请传 checkpoint 根目录，"
        "例：mmarl_models/sumo_baseline_raw"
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

    # ────────────────────────────────────────────────────────────
    # 三件套：args / algo_args / env_args
    # ────────────────────────────────────────────────────────────
    exp_name = cli.run_name or f"sumo_llm_role_{datetime.now():%Y%m%d_%H%M%S}"
    args = {
        # ⚡ 关键 swap：训练时是 "pettingzoo_sumo" / "sumo"，
        # 执行时换成 "sumo_llm"，触发带 LLM 的 env factory
        "env": "sumo_llm",
        "algo": cli.algo,
        "exp_name": exp_name,
    }

    # render 模式覆盖
    algo_args["render"]["use_render"] = True
    algo_args["render"]["render_episodes"] = cli.episodes
    # 单线程：LLM 并发已在 manager 内部，env 层不再叠并行
    algo_args["render"]["n_render_threads"] = 1
    algo_args["train"]["model_dir"] = str(models_dir)
    algo_args["seed"]["seed"] = cli.seed
    algo_args["seed"]["seed_specify"] = True

    # 环境参数覆盖
    env_args["num_seconds"] = cli.num_seconds

    print(
        f"[2/3] env=sumo_llm  algo={cli.algo}  "
        f"episodes={cli.episodes}  num_seconds={cli.num_seconds}"
    )
    print(f"      exp_name={exp_name}")

    # ────────────────────────────────────────────────────────────
    # 启动 Runner -> restore checkpoint -> render
    # ────────────────────────────────────────────────────────────
    runner_cls = RUNNER_REGISTRY[cli.algo]
    runner = runner_cls(args, algo_args, env_args)
    runner.restore()

    print("[3/3] start rollout ... ")
    print("      （LLM 角色每 llm_frequency 步打印一次，看下方 [sumo_llm_role] 行）")
    print("─" * 60)
    runner.render()
    runner.close()
    print("─" * 60)
    print("done")


if __name__ == "__main__":
    main()
