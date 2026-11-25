"""全21路口真实LLM决策探针；有请求预算，不把短接口试验当性能结论。"""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
import json
import os
from pathlib import Path

from dotenv import dotenv_values

from evaluate_ingolstadt21_frozen import default_policy
from mmarl_custom.customized_envs.sumo_ingolstadt21.exp_config import Ingolstadt21DTDEEnvConfig
from mmarl_custom.decision.llm import ChatSettings, CompatibleChatClient
from mmarl_custom.envs.sumo.evaluation import evaluate_episode
from mmarl_custom.envs.sumo.llm_decision import NetworkLLMRuntime


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='https://integrate.api.nvidia.com/v1')
    parser.add_argument('--model', default='nvidia/nemotron-3.5-bolt-e4b')
    parser.add_argument('--max-tokens', type=int, default=256)
    parser.add_argument('--timeout', type=float, default=30)
    parser.add_argument('--key-env', default='NVIDIA_API_KEY')
    parser.add_argument('--seconds', type=int, default=200)
    parser.add_argument('--decision-start', type=int, default=180)
    parser.add_argument('--max-requests', type=int, default=42)
    parser.add_argument('--seed', type=int, default=9001)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.decision_start < args.seconds <= 3600 or args.seconds % 10 or args.decision_start % 10:
        parser.error('Require aligned 0 <= decision-start < seconds <= 3600')
    if args.max_requests < 21*(args.seconds-args.decision_start)//10:
        parser.error('Request budget must cover all21 for every requested frame')
    env_values = dotenv_values('.env')
    key = os.environ.get(args.key_env) or env_values.get(args.key_env)
    if not key:
        parser.error('Selected API key environment variable is not configured')
    assert key is not None
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    # 只保存变量名，不序列化凭据。
    (output / 'protocol.json').write_text(json.dumps(vars(args), default=str, indent=2))
    client = CompatibleChatClient(ChatSettings(args.base_url, args.model, timeout_s=args.timeout,
                                              max_tokens=args.max_tokens), key)
    modifier = partial(NetworkLLMRuntime, client=client, max_requests=args.max_requests,
                       decision_start_s=args.decision_start, workers=args.workers)
    with (output / 'python.log').open('w') as log, redirect_stdout(log), redirect_stderr(log):
        result = evaluate_episode('ippo_latest', args.seed, output, args.seconds,
            Ingolstadt21DTDEEnvConfig(), default_policy('ippo_latest'), modifier)
    print(json.dumps(result['compensation'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
