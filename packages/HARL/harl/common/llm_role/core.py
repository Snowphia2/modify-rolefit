"""
================================================================
LLM Role —— 共享核心
================================================================
把"调 LLM 拿一个受限角色分类"抽到单点，让各环境的 *_llm_manager
只关心"agent 的 obs → prompt 文本"，不再重复实现：
    - OpenAI client 初始化
    - .env 三件套加载
    - JSON 解析与容错
    - Role 枚举（跨环境通用）

设计要点：
- 不依赖 harl.envs.harl_env_llm 的 LLMConfig，避免和老 LLMManager 抽象耦合
- 但 LLMConfig 的字段与 harl_env_llm 保持一致，可互换
- OpenAI client 线程安全，可在 ThreadPoolExecutor 中并行复用
================================================================
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI


# ════════════════════════════════════════════════════════════════
# Role：共享角色标签集合（具体使用哪一组，由各环境自行指定）
# ════════════════════════════════════════════════════════════════
class Role(str, Enum):
    """节点角色标签。"""

    # 旧四类：sumo / mapdn 仍在使用
    STABLE = "稳定节点"
    RISK = "风险节点"
    RECOVERY = "恢复节点"
    SOURCE = "源头节点"

    # MultiWalker 三类：当前策略切换实验使用
    ROUTINE = "常规节点"
    SUPPORT = "支撑节点"
    PROBLEM = "问题节点"


DEFAULT_ROLE_SET: list[Role] = [
    Role.STABLE,
    Role.RISK,
    Role.RECOVERY,
    Role.SOURCE,
]

MW_THREE_ROLE_SET: list[Role] = [
    Role.ROUTINE,
    Role.SUPPORT,
    Role.PROBLEM,
]

ALL_ROLE_LABELS: list[str] = [r.value for r in Role]


def parse_role_text(
    text: str,
    allowed_roles: Optional[list[Role]] = None,
) -> Role:
    """容错解析：去前后空白/引号、做子串匹配。"""
    cleaned = text.strip().strip('"').strip("'")
    candidates = allowed_roles or DEFAULT_ROLE_SET
    for role in candidates:
        if role.value in cleaned:
            return role
    raise ValueError(f"LLM 返回无法解析为 Role: {text!r}")


def _build_role_output_instruction(allowed_roles: list[Role]) -> str:
    labels = "\n".join(f"- {role.value}" for role in allowed_roles)
    return f"""
请严格输出 JSON，格式如下（不要 markdown、不要解释、不要多余文字）：
{{"role": "<标签>"}}

<标签> 必须是下列标签之一（一字不差）：
{labels}
""".strip()


# ════════════════════════════════════════════════════════════════
# LLMConfig & client：从 .env 加载三件套
# ════════════════════════════════════════════════════════════════
@dataclass
class LLMConfig:
    model: str
    api_key: str
    base_url: str


def load_llm_config() -> LLMConfig:
    """从仓库根目录 .env 读 OPENAI_* 三件套，缺失则抛错。"""
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model = os.getenv("OPENAI_MODEL")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY 未设置，请检查仓库根目录 .env")
    if not model:
        raise RuntimeError("OPENAI_MODEL 未设置，请检查仓库根目录 .env")
    return LLMConfig(model=model, api_key=api_key, base_url=base_url)


def build_client(cfg: Optional[LLMConfig] = None) -> tuple[OpenAI, LLMConfig]:
    """建 OpenAI client（如果不传 cfg，自动从 .env 加载）。

    client 是线程安全的，可在 ThreadPoolExecutor 中并行复用。
    """
    cfg = cfg or load_llm_config()
    return OpenAI(api_key=cfg.api_key, base_url=cfg.base_url), cfg


# ════════════════════════════════════════════════════════════════
# ask_role：单 agent 单次调用入口
# ════════════════════════════════════════════════════════════════
@dataclass
class RoleAskResult:
    """ask_role 的返回值：角色 + 用量统计。"""

    role: Role
    tokens: int       # API 总 token 数（prompt + completion）；-1 表示未取到
    time_sec: float   # API 调用耗时（秒）


def ask_role(
    client: OpenAI,
    cfg: LLMConfig,
    prompt: str,
    temperature: float = 0.0,
    allowed_roles: Optional[list[Role]] = None,
) -> RoleAskResult:
    """单次调用：拼上输出约束，调 LLM，解析为 Role，并附带 token/time 统计。

    本函数线程安全：可在 ThreadPoolExecutor 里并行调多次。
    """
    allowed = allowed_roles or DEFAULT_ROLE_SET
    full_prompt = f"{prompt}\n\n{_build_role_output_instruction(allowed)}"
    t0 = time.time()
    resp = client.chat.completions.create(
        model=cfg.model,
        messages=[{"role": "user", "content": full_prompt}],
        temperature=temperature,
    )
    elapsed = time.time() - t0

    raw = resp.choices[0].message.content
    if raw is None:
        raise RuntimeError("LLM 返回为空")

    usage = getattr(resp, "usage", None)
    tokens = int(usage.total_tokens) if usage is not None else -1

    # ── 先按 JSON 解析；失败则退回纯文本子串匹配（兜底） ──
    try:
        parsed = json.loads(raw)
        role = parse_role_text(str(parsed["role"]), allowed)
    except (json.JSONDecodeError, KeyError):
        role = parse_role_text(raw, allowed)

    return RoleAskResult(role=role, tokens=tokens, time_sec=elapsed)


# ════════════════════════════════════════════════════════════════
# ask_roles_batch：一次调用，所有 agent 角色一起出
# ════════════════════════════════════════════════════════════════
# 用于「源头节点 = 第一个出问题的节点」这类需要全局比较的判断：
# 必须让 LLM 同时看到所有节点状态，才能选出"第一个 / 最严重"的那个。
# ════════════════════════════════════════════════════════════════


def _build_batch_instruction(
    agent_ids: list[str],
    allowed_roles: list[Role],
    *,
    include_reasoning: bool = True,
) -> str:
    """生成批量角色分类的 JSON 输出约束。"""
    roles_block = "\n".join(f'    "{aid}": "<标签>",' for aid in agent_ids)
    labels_block = "\n".join(f"- {role.value}" for role in allowed_roles)
    reasoning_block = ""
    if include_reasoning:
        explanations = "\n".join(f'    "{aid}": "<一句话理由>",' for aid in agent_ids)
        reasoning_block = f',\n  "reasoning": {{\n{explanations.rstrip(",")}\n  }}'
    return f'''请严格输出 JSON，不要 markdown 或额外文字：
{{
  "roles": {{
{roles_block.rstrip(",")}
  }}{reasoning_block}
}}
标签只能是：
{labels_block}
key 必须完整覆盖：{agent_ids}'''

@dataclass
class RolesBatchAskResult:
    """ask_roles_batch 的返回值：所有 agent 的角色 dict + 用量统计。"""

    roles: dict[str, Role]                       # agent_id -> Role
    tokens: int                                  # API 总 token 数；-1 表示未取到
    time_sec: float                              # API 调用耗时（秒）
    # ── 调试/落盘用 ──（不影响生产，可选消费）
    prompt: str = ""                             # 实际发给 LLM 的完整 prompt
    response_raw: str = ""                       # LLM 原始返回文本
    reasoning: dict[str, str] = field(default_factory=dict)  # agent_id -> 一句话理由


def ask_roles_batch(
    client: OpenAI,
    cfg: LLMConfig,
    prompt: str,
    agent_ids: list[str],
    temperature: float = 0.0,
    allowed_roles: Optional[list[Role]] = None,
    fallback_role: Optional[Role] = None,
    include_reasoning: bool = True,
) -> RolesBatchAskResult:
    """单次调用：所有 agent 角色一次出齐。

    Args:
        prompt: 完整 prompt，应包含所有 agent 的状态摘要 + 任务说明
        agent_ids: 期望 LLM 输出的 key 列表（顺序无关）

    Returns:
        roles: {agent_id: Role}，**保证**包含 agent_ids 里所有 key
               （LLM 漏掉的 key 用 fallback_role 兜底，并在 stderr 打 WARN）
    """
    allowed = allowed_roles or DEFAULT_ROLE_SET
    fallback = fallback_role or allowed[0]
    full_prompt = f"{prompt}\n\n{_build_batch_instruction(agent_ids, allowed, include_reasoning=include_reasoning)}"

    # ── 调试开关：LLM_ROLE_VERBOSE=1 时把 prompt 打到 stderr ──
    if os.environ.get("LLM_ROLE_VERBOSE"):
        import sys
        print("\n" + "═" * 60, file=sys.stderr)
        print(f"[llm_role] PROMPT (agents={agent_ids}):", file=sys.stderr)
        print("─" * 60, file=sys.stderr)
        print(full_prompt, file=sys.stderr)
        print("═" * 60 + "\n", file=sys.stderr)

    t0 = time.time()
    resp = client.chat.completions.create(
        model=cfg.model,
        messages=[{"role": "user", "content": full_prompt}],
        temperature=temperature,
    )
    elapsed = time.time() - t0

    raw = resp.choices[0].message.content
    if raw is None:
        raise RuntimeError("LLM 返回为空")

    if os.environ.get("LLM_ROLE_VERBOSE"):
        import sys
        print(f"[llm_role] RESPONSE: {raw}\n", file=sys.stderr)

    usage = getattr(resp, "usage", None)
    tokens = int(usage.total_tokens) if usage is not None else -1

    # ── 解析：兼容两种形式（{"roles": {...}} 或直接 {...}） ──
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        # 兜底：从原始文本里抠出第一个 {...} 块
        start = raw.find("{")
        end = raw.rfind("}")
        if start < 0 or end <= start:
            raise RuntimeError(f"LLM 返回无法解析为 JSON: {raw!r}")
        parsed = json.loads(raw[start : end + 1])

    roles_dict_raw = parsed.get("roles", parsed)
    if not isinstance(roles_dict_raw, dict):
        raise RuntimeError(f"LLM 返回 'roles' 字段不是 dict: {roles_dict_raw!r}")

    roles: dict[str, Role] = {}
    for aid in agent_ids:
        if aid in roles_dict_raw:
            try:
                roles[aid] = parse_role_text(str(roles_dict_raw[aid]), allowed)
                continue
            except ValueError:
                pass
        # LLM 漏了/标签错 → 兜底为 fallback_role + 警告
        import sys
        print(
            f"[llm_role][WARN] LLM 输出缺失或无法解析 agent={aid!r}，"
            f"raw={roles_dict_raw.get(aid)!r}，兜底为 {fallback.value}",
            file=sys.stderr,
        )
        roles[aid] = fallback

    # ── 解析 reasoning（可选；缺失则空 dict） ──
    reasoning: dict[str, str] = {}
    reasoning_raw = parsed.get("reasoning", {})
    if isinstance(reasoning_raw, dict):
        for aid in agent_ids:
            val = reasoning_raw.get(aid, "")
            reasoning[aid] = str(val) if val is not None else ""

    return RolesBatchAskResult(
        roles=roles,
        tokens=tokens,
        time_sec=elapsed,
        prompt=full_prompt,
        response_raw=raw,
        reasoning=reasoning,
    )
