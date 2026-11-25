"""结构化LLM动作决策；不包含按路口编写的放行规则。"""

from dataclasses import dataclass
import json
import math
from typing import Any, Protocol
from urllib.error import HTTPError
from urllib.request import Request, urlopen


SYSTEM = (
    'You control ONE traffic intersection. Use only the supplied local observations and legal phase descriptions. '
    'Choose the next requested green phase to reduce total vehicle waiting, avoid persistent starvation, '
    'and avoid sending vehicles into locally observed blocked exits. Consider switching losses. '
    'Every intersection uses these same instructions. Phase IDs have no universal meaning: read the supplied movements. '
    'The simulator enforces yellow transitions and minimum/maximum green constraints. '
    'The IPPO proposal is a baseline suggestion, not an instruction. Forecasts, if supplied, are estimates, not facts. '
    'Halting dictionaries are sparse: an unlisted measured lane has zero halting vehicles within detector coverage. '
    'Return exactly a JSON object with phase_id (integer from legal_phase_ids) and reason (brief string). '
    'Do not output markdown, extra fields, or a chain of thought.'
)


class ChatClient(Protocol):
    def complete(self, system: str, payload: dict[str, Any]) -> tuple[str, dict[str, Any]]: ...


@dataclass(frozen=True)
class ChatSettings:
    base_url: str
    model: str
    timeout_s: float = 45
    max_tokens: int = 192

    def __post_init__(self) -> None:
        if not self.model or not self.base_url.startswith(('https://', 'http://127.0.0.1', 'http://localhost')):
            raise ValueError('Require a model and HTTPS or loopback endpoint')
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0 or self.max_tokens <= 0:
            raise ValueError('Timeout and token limit must be positive')


class CompatibleChatClient:
    def __init__(self, settings: ChatSettings, api_key: str):
        self.settings, self._api_key = settings, api_key

    def complete(self, system: str, payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        body = dict(model=self.settings.model, temperature=0, max_tokens=self.settings.max_tokens,
                    messages=[dict(role='system', content=system), dict(role='user', content=json.dumps(payload, allow_nan=False))])
        request = Request(self.settings.base_url.rstrip('/')+'/chat/completions',
                          data=json.dumps(body, allow_nan=False).encode(),
                          headers={'Authorization': 'Bearer '+self._api_key, 'Content-Type': 'application/json'})
        try:
            with urlopen(request, timeout=self.settings.timeout_s) as response:
                data = json.load(response)
        except HTTPError as error:
            # 不记录请求头、凭据或可能含敏感内容的服务端错误体。
            raise RuntimeError(f'Chat endpoint returned HTTP {error.code}') from None
        if not data.get('choices') or data['choices'][0].get('finish_reason') not in ('stop', None):
            raise ValueError('LLM response missing or truncated')
        content = data['choices'][0]['message']['content']
        if not isinstance(content, str):
            raise ValueError('LLM response has no text content')
        return content, dict(model=data.get('model', self.settings.model), usage=data.get('usage', {}))


def parse_phase(content: str, legal: list[int]) -> tuple[int, str]:
    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate JSON key')
            result[key] = value
        return result
    data = json.loads(content, object_pairs_hook=no_duplicates)
    if not isinstance(data, dict) or set(data) != {'phase_id', 'reason'}:
        raise ValueError('Expected phase_id and reason only')
    if type(data['phase_id']) is not int or data['phase_id'] not in legal:
        raise ValueError('LLM selected an illegal phase')
    if not isinstance(data['reason'], str) or not 0 < len(data['reason']) <= 1000:
        raise ValueError('Invalid reason')
    return data['phase_id'], data['reason']


class LocalLLMDecision:
    def __init__(self, client: ChatClient):
        self.client = client

    def choose(self, observation: dict[str, Any]) -> dict[str, Any]:
        raw, metadata = self.client.complete(SYSTEM, observation)
        phase, reason = parse_phase(raw, observation['legal_phase_ids'])
        return dict(phase_id=phase, reason=reason, raw_response=raw, **metadata)
