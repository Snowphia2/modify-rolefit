"""
================================================================
LLM Role Inspect —— MW 调用现场快照（PNG + JSON）
================================================================
每次 LLM 角色调用时，落盘一对文件：

    {out_dir}/ep{N}_step{S:05d}.png    ← 真实 pygame 渲染帧
    {out_dir}/ep{N}_step{S:05d}.json   ← step + roles + prompt + response（瘦身）

启用：export LLM_ROLE_INSPECT_DIR=/tmp/mw_inspect
不设环境变量则完全不落盘，零开销。

设计要点：
- pygame headless 通过 SDL_VIDEODRIVER=dummy 内置驱动解决，
  不依赖 pyvirtualdisplay / Xvfb 进程。本模块 import 时设置 setdefault，
  不覆盖用户已有的 DISPLAY 配置。
- 直接调 raw_env.render() 拿 rgb_array，不走 env.render() override。
- JSON 只存"人能读懂的"——step / roles / prompt / response，
  不写 dataclass 数字（用户表示看不懂；事后想分析另写脚本批跑）。
================================================================
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

# ── 关键：在 pygame 任何 import 之前设 dummy 驱动 ──
# setdefault 保证不会覆盖用户的实际 DISPLAY 配置（比如本地开发机）
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
from PIL import Image


def dump_inspection(
    out_dir: str,
    episode_idx: int,
    step: int,
    raw_env: Any,
    prompt: str,
    response_raw: str,
    roles: dict[str, str],
    reasoning: dict[str, str] | None = None,
) -> None:
    """落盘一对 PNG + JSON 文件。

    Args:
        out_dir: 输出目录（不存在会自动创建）
        episode_idx: 当前 episode 序号（HARL Runner 给的）
        step: 当前 env.cur_step
        raw_env: real_env / MultiWalkerEnv 实例（用于调 render）
        prompt: 实际发给 LLM 的完整 prompt 文本
        response_raw: LLM 原始返回文本
        roles: {agent_id: role_value_string}，用于 JSON 摘要
    """
    os.makedirs(out_dir, exist_ok=True)
    stem = f"ep{episode_idx}_step{step:05d}"

    # ── 1) 真实游戏帧（PNG） ──
    # raw_env = pettingzoo raw_env 包装；raw_env.env = MultiWalkerEnv 底层。
    # 底层 render 需要 render_mode == "rgb_array" 才返回数组，幂等设置一次即可。
    _ensure_rgb_array_mode(raw_env)
    png_path = os.path.join(out_dir, f"{stem}.png")
    try:
        frame = raw_env.render()
        if isinstance(frame, np.ndarray):
            Image.fromarray(frame.astype(np.uint8)).save(png_path)
        else:
            _warn(f"render() 返回非 ndarray: {type(frame).__name__}，跳过 PNG")
    except Exception as e:
        _warn(f"render 失败: {type(e).__name__}: {e}，跳过 PNG")

    # ── 2) 元数据（JSON，瘦身版） ──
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


def _ensure_rgb_array_mode(raw_env: Any) -> None:
    """幂等：把 raw_env 链路上的 render_mode 设为 rgb_array。

    multiwalker.raw_env.render() 委托给 self.env.render()（多个 _env_* 变体之一），
    内部依据 render_mode 决定是否返回 rgb_array。HARL 默认不设这个模式，
    所以第一次落盘时把它打开即可。
    """
    inner = getattr(raw_env, "env", None)
    if inner is None:
        return
    if getattr(inner, "render_mode", None) != "rgb_array":
        try:
            inner.render_mode = "rgb_array"
        except AttributeError:
            _warn("无法设置 inner.render_mode，render 可能返回 None")
    # 部分变体把 render_mode 也存在外层包装上，一并对齐
    if hasattr(raw_env, "render_mode"):
        try:
            raw_env.render_mode = "rgb_array"
        except AttributeError:
            pass


def _warn(msg: str) -> None:
    print(f"[llm_role_inspect][WARN] {msg}", file=sys.stderr)
