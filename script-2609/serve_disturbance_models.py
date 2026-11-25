"""每个配对实验独占的本地模型服务，固定随机种子并预热冻结权重。"""

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from numeric_dynamics_probe import ModelRegistry, serve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--ready-file', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    random.seed(11)
    np.random.seed(11)
    torch.manual_seed(11)
    registry = ModelRegistry(Path('outputs-2609/261023/numeric_dynamics_runtime'))
    request = dict(context_times=list(range(8)), context_states=[[float(i+1)] for i in range(8)], future_times=[8., 8.5, 9.])
    identities = {}
    for model in ('fim-ode', 'odeformer'):
        response = registry.predict(dict(model=model, **request))
        identities[model] = {k: response[k] for k in ['parameter_count', 'trained_or_finetuned', 'supports_action_intervention']}
    # 预热已完成后，实验的随机序列从明确固定状态重新开始。
    random.seed(11)
    np.random.seed(11)
    torch.manual_seed(11)
    args.ready_file.write_text(json.dumps(dict(seed=11, identities=identities), indent=2))
    serve(registry, '127.0.0.1', args.port)


if __name__ == '__main__':
    main()
