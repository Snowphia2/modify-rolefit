from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from enum import Enum

from openai import BadRequestError, OpenAI

from .core import LLMConfig


class SwitchStage(str, Enum):
    BALANCED = 'balanced'
    REDISTRIBUTION = 'redistribution'
    STABILIZATION = 'stabilization'


ALL_SWITCH_STAGE_LABELS: list[str] = [stage.value for stage in SwitchStage]


@dataclass
class StageSwitchAskResult:
    stage: SwitchStage
    tokens: int
    time_sec: float
    prompt: str = ''
    response_raw: str = ''
    reasoning: str = ''


STAGE_SWITCH_OUTPUT_INSTRUCTION = f"""
请严格输出 JSON，格式如下（不要 markdown、不要解释、不要多余文字）：
{{
  "target_stage": "<阶段>",
  "reasoning": "<一句话理由>"
}}

<阶段> 必须是下列三个之一（一字不差）：
- {ALL_SWITCH_STAGE_LABELS[0]}
- {ALL_SWITCH_STAGE_LABELS[1]}
- {ALL_SWITCH_STAGE_LABELS[2]}

`reasoning` 用中文简短解释为什么选这个阶段，引用 roles 的分布特征即可。
""".strip()


def parse_switch_stage_text(text: str) -> SwitchStage:
    cleaned = text.strip().strip('"').strip("'")
    for stage in SwitchStage:
        if stage.value in cleaned:
            return stage
    raise ValueError(f'LLM 返回无法解析为 SwitchStage: {text!r}')


def _parse_stage_switch_payload(raw: str) -> dict[str, object]:
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    search_from = 0
    while True:
        start = raw.find('{', search_from)
        if start < 0:
            break
        try:
            parsed, _ = decoder.raw_decode(raw[start:])
        except json.JSONDecodeError:
            search_from = start + 1
            continue
        if isinstance(parsed, dict):
            return parsed
        search_from = start + 1

    stage_match = re.search(
        r'"?(?:target_stage|stage)"?\s*[:=]\s*"?(balanced|redistribution|stabilization)"?',
        raw,
        flags=re.IGNORECASE,
    )
    reasoning_match = re.search(
        r'"?reasoning"?\s*[:=]\s*"([^"\\]*(?:\\.[^"\\]*)*)"',
        raw,
        flags=re.DOTALL,
    )
    if stage_match:
        reasoning = reasoning_match.group(1) if reasoning_match else ''
        return {
            'target_stage': stage_match.group(1).lower(),
            'reasoning': bytes(reasoning, 'utf-8').decode('unicode_escape') if reasoning else '',
        }

    return {'target_stage': raw, 'reasoning': ''}


def ask_stage_switch(
    client: OpenAI,
    cfg: LLMConfig,
    prompt: str,
    temperature: float = 0.0,
    include_reasoning: bool = True,
) -> StageSwitchAskResult:
    output_instruction = STAGE_SWITCH_OUTPUT_INSTRUCTION if include_reasoning else "严格输出 JSON，不要 markdown 或额外文字： {\"target_stage\": \"balanced|redistribution|stabilization\"}"
    full_prompt = f"{prompt}\n\n{output_instruction}"
    t0 = time.time()
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=cfg.model,
                messages=[{"role": "user", "content": full_prompt}],
                temperature=temperature,
            )
            break
        except BadRequestError as exc:
            is_transient_upstream_rejection = "v_api_biz_error" in str(exc)
            if not is_transient_upstream_rejection or attempt == 2:
                raise
            time.sleep(2**attempt)
    elapsed = time.time() - t0

    raw = resp.choices[0].message.content
    if raw is None:
        raise RuntimeError('LLM 返回为空')

    usage = getattr(resp, 'usage', None)
    tokens = int(usage.total_tokens) if usage is not None else -1

    parsed = _parse_stage_switch_payload(raw)
    stage_raw = parsed.get('target_stage', parsed.get('stage', ''))
    reasoning_raw = parsed.get('reasoning', '')
    stage = parse_switch_stage_text(str(stage_raw))

    return StageSwitchAskResult(
        stage=stage,
        tokens=tokens,
        time_sec=elapsed,
        prompt=full_prompt,
        response_raw=raw,
        reasoning=str(reasoning_raw) if reasoning_raw is not None else '',
    )
