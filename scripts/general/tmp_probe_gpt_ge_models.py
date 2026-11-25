#!/usr/bin/env python
"""探测 gpt.ge OpenAI 兼容接口下的模型/base_url 组合。"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass


DEFAULT_MODELS = [
    "gpt-5.6-sol",
    "DeepSeek-V4-Pro",
    "claude-sonnet-5",
    "claude-opus-4-8",
]

BASE_URL_CANDIDATES = [
    "https://api.gpt.ge/v1",
    "https://api.gpt.ge/v1/",
    "https://api.gpt.ge/v1/chat/completions",
]

TEST_PROMPT = (
    "你是一个严格遵循格式的助手。"
    "请只返回一行 JSON，不要解释，不要 markdown。"
    '格式: {"sum":5,"capital":"Paris","word":"hot"}。'
    "问题：2+3 等于几？法国首都是什么？cold 的反义词是什么？"
)


@dataclass
class ProbeResult:
    model: str
    base_url: str
    ok: bool
    status_code: int
    detail: str
    raw_json: str


def build_endpoint(base_url: str) -> str:
    base_url = base_url.rstrip("/")
    if base_url.endswith("/chat/completions"):
        return base_url
    if base_url.endswith("/v1"):
        return f"{base_url}/chat/completions"
    return f"{base_url}/v1/chat/completions"


def call_openai_compat(api_key: str, model: str, base_url: str) -> ProbeResult:
    endpoint = build_endpoint(base_url)
    temperature = 1 if model == "kimi-k3" else 0
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": TEST_PROMPT}],
        "temperature": temperature,
        "max_tokens": 256,
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            raw = response.read().decode("utf-8")
            data = json.loads(raw)
            message = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
            )
            return ProbeResult(
                model=model,
                base_url=base_url,
                ok=True,
                status_code=response.status,
                detail=message[:300],
                raw_json=raw[:1200],
            )
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        return ProbeResult(
            model=model,
            base_url=base_url,
            ok=False,
            status_code=exc.code,
            detail=detail,
            raw_json=detail,
        )
    except Exception as exc:  # noqa: BLE001
        return ProbeResult(
            model=model,
            base_url=base_url,
            ok=False,
            status_code=-1,
            detail=f"{type(exc).__name__}: {exc}",
            raw_json=f"{type(exc).__name__}: {exc}",
        )


def main() -> int:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("缺少 OPENAI_API_KEY", file=sys.stderr)
        return 2

    print("开始探测 gpt.ge OpenAI 兼容接口")
    print(f"模型: {', '.join(DEFAULT_MODELS)}")
    print(f"候选 base_url 数量: {len(BASE_URL_CANDIDATES)}")
    print()

    successes: list[ProbeResult] = []
    failures: list[ProbeResult] = []

    for base_url in BASE_URL_CANDIDATES:
        print(f"=== 测试 base_url: {base_url} ===")
        for model in DEFAULT_MODELS:
            result = call_openai_compat(api_key, model, base_url)
            bucket = successes if result.ok else failures
            bucket.append(result)
            status = "OK" if result.ok else "FAIL"
            temperature = 1 if model == "kimi-k3" else 0
            print(f"[{status}] model={model} status={result.status_code} temperature={temperature} max_tokens=256")
            print(f"      detail={result.detail}")
            print(f"      raw_json={result.raw_json}")
        print()

    print("=== 汇总 ===")
    if successes:
        print("成功组合：")
        for item in successes:
            print(
                f"- model={item.model} | base_url={item.base_url} | "
                f"status={item.status_code} | detail={item.detail} | raw_json={item.raw_json}"
            )
    else:
        print("没有成功组合")

    if failures:
        print()
        print("失败组合：")
        for item in failures:
            print(
                f"- model={item.model} | base_url={item.base_url} | "
                f"status={item.status_code} | detail={item.detail} | raw_json={item.raw_json}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
