

from __future__ import annotations

import json
import os
import sys
from typing import Any

import numpy as np
from PIL import Image


def dump_inspection(
    out_dir: str,
    episode_idx: int,
    step: int,
    sumo_rl_env: Any,
    prompt: str,
    response_raw: str,
    roles: dict[str, str],
    reasoning: dict[str, str] | None = None,
) -> None:
    """落盘一对 PNG + JSON 文件。

    Args:
        out_dir: 输出目录（不存在会自动创建）
        episode_idx: 当前 episode 序号
        step: 当前 cur_step
        sumo_rl_env: SumoEnvironment 实例（real_env.env），render() 返回 ndarray
        prompt: 实际发给 LLM 的完整 prompt 文本
        response_raw: LLM 原始返回文本
        roles: {agent_id: role_value_string}
        reasoning: {agent_id: 一句话理由}，可选
    """
    os.makedirs(out_dir, exist_ok=True)
    stem = f"ep{episode_idx}_step{step:05d}"

    # ── 1) 真实 sumo 渲染帧（PNG） ──
    png_path = os.path.join(out_dir, f"{stem}.png")
    try:
        frame = sumo_rl_env.render()
        if isinstance(frame, np.ndarray):
            Image.fromarray(frame.astype(np.uint8)).save(png_path)
        else:
            _warn(f"render() 返回非 ndarray: {type(frame).__name__}，跳过 PNG")
    except Exception as e:
        _warn(f"render 失败: {type(e).__name__}: {e}，跳过 PNG")

    # ── 2) 元数据（JSON） ──
    json_path = os.path.join(out_dir, f"{stem}.json")
    payload = {
        "episode": episode_idx,
        "step": step,
        "roles": roles,
        "reasoning": reasoning or {},
        "prompt": prompt,
        "response_raw": response_raw,
    }
    try:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    except Exception as e:
        _warn(f"写 JSON 失败: {type(e).__name__}: {e}")


def _warn(msg: str) -> None:
    print(f"[sumo_llm_role_inspect][WARN] {msg}", file=sys.stderr)
