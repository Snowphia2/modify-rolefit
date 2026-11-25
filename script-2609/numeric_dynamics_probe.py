"""预训练模型连通性样例、本地数值 API 与 JSON 请求推理。"""

import argparse
from dataclasses import asdict
from datetime import datetime
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
from threading import Lock
import traceback
from typing import Any

import numpy as np

from mmarl_custom.world_models.numeric_backends import FIMODEPredictor, ODEFormerPredictor
from mmarl_custom.world_models.prediction import TrajectoryRequest
from output_paths import dated_output


class ModelRegistry:
    def __init__(self, runtime: Path):
        self.runtime = runtime.resolve()
        self.models: dict[str, Any] = {}
        self.lock = Lock()

    def predict(self, payload: dict) -> dict:
        model = payload['model']
        if model not in ('fim-ode', 'odeformer'):
            raise ValueError(f'Unknown model: {model}')
        request = TrajectoryRequest(**{k: v for k, v in payload.items() if k != 'model'})
        # 先验证 JSON，避免在无效请求上加载权重。
        request.arrays(3 if model == 'fim-ode' else 6)
        with self.lock:
            if model not in self.models:
                if model == 'fim-ode':
                    self.models[model] = FIMODEPredictor(self.runtime / 'weights/fim-ode/base_model/checkpoints/best-model')
                else:
                    self.models[model] = ODEFormerPredictor(self.runtime / 'weights/odeformer.pt')
            return asdict(self.models[model].predict(request))


def serve(registry: ModelRegistry, host: str, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        def respond(self, code: int, body: dict) -> None:
            encoded = json.dumps(body, allow_nan=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            if self.path == '/health':
                self.respond(200, {'status': 'ready', 'loaded_models': list(registry.models),
                                   'supports_action_intervention': False})
            else:
                self.respond(404, {'error': 'Not found'})

        def do_POST(self) -> None:
            if self.path != '/predict':
                self.respond(404, {'error': 'Not found'})
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 2_000_000:
                    raise ValueError('Request body must be 1..2000000 bytes')
                payload = json.loads(self.rfile.read(length))
                self.respond(200, registry.predict(payload))
            except (ValueError, TypeError, KeyError) as exc:
                self.respond(400, {'error': str(exc)})
            except Exception as exc:
                traceback.print_exc()
                self.respond(500, {'error': str(exc)})

    # ODEFormer 的官方超时器使用 SIGALRM，必须在主线程执行；请求在这里顺序处理。
    server = HTTPServer((host, port), Handler)
    print(f'Numeric dynamics API: http://{host}:{server.server_port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def demo(registry: ModelRegistry, model_names: list[str], output: Path) -> dict:
    import torch

    torch.manual_seed(11)
    np.random.seed(11)
    times = np.linspace(0, 10, 64)
    future = np.linspace(10.1, 12, 20)

    def oscillator(t: np.ndarray) -> np.ndarray:
        # 官方 ODEFormer README 的数值例子，增加不提供给模型的未来检验区间。
        return np.stack([2.3 * np.cos(t + 0.5), 1.2 * np.sin(t + 0.1)], axis=1)

    request = TrajectoryRequest(times.tolist(), oscillator(times).tolist(), future.tolist())
    output.mkdir(parents=True, exist_ok=True)
    (output / 'request.json').write_text(json.dumps(asdict(request), indent=2))
    report: dict[str, Any] = {'created_at': datetime.now().astimezone().isoformat(),
                              'sample': 'official_odeformer_readme_oscillator_with_future_holdout',
                              'trained_or_finetuned': False, 'traffic_integration': False, 'models': {}}
    expected = oscillator(future)
    predictions = {}
    for name in model_names:
        try:
            result = registry.predict({'model': name, **asdict(request)})
            prediction = np.asarray(result['predicted_states'])
            result['future_mse'] = float(np.mean((prediction - expected) ** 2))
            result['future_mae'] = float(np.mean(np.abs(prediction - expected)))
            result['persistence_mse'] = float(np.mean((oscillator(times)[-1] - expected) ** 2))
            result['status'] = 'ok'
            predictions[name] = prediction
        except Exception as exc:
            traceback.print_exc()
            result = {'status': 'error', 'error': str(exc), 'exception': type(exc).__name__}
        report['models'][name] = result
        (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    weights = []
    for path in sorted((registry.runtime / 'weights').rglob('*')):
        if path.is_file() and path.suffix in ('.pt', '.safetensors', '.json') and '.cache' not in path.parts:
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)
            weights.append({'path': str(path), 'bytes': path.stat().st_size, 'sha256': digest.hexdigest()})
    report['weights'] = weights
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    np.savez_compressed(output / 'trajectories.npz', context_times=times, context_states=oscillator(times),
                        future_times=future, ground_truth=expected, **predictions)
    if predictions:
        import matplotlib

        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
        for dim, ax in enumerate(axes):
            ax.plot(times, oscillator(times)[:, dim], color='gray', label='Context')
            ax.plot(future, expected[:, dim], 'k--', label='Future truth (not model input)')
            for name, prediction in predictions.items():
                ax.plot(future, prediction[:, dim], label=name)
            ax.axvline(10, color='gray', linestyle=':')
            ax.set(xlabel='Time', ylabel=f'State {dim}')
            ax.legend(fontsize=7)
        fig.suptitle('Pretrained numeric dynamics: inference only, analytical oscillator')
        fig.savefig(output / 'oscillator_predictions.png', dpi=170)
        plt.close(fig)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-root', type=Path, default=Path('outputs-2609/261023/numeric_dynamics_runtime'))
    parser.add_argument('--model', choices=['fim-ode', 'odeformer', 'both'], default='both')
    parser.add_argument('--input', type=Path, help='TrajectoryRequest JSON; model comes from --model')
    parser.add_argument('--output', type=Path, default=dated_output('numeric_dynamics_probe'))
    parser.add_argument('--serve', action='store_true')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8011)
    args = parser.parse_args()
    os.environ['NUMEXPR_NUM_THREADS'] = '2'
    import torch

    torch.set_num_threads(2)
    registry = ModelRegistry(args.runtime_root)
    if args.serve:
        serve(registry, args.host, args.port)
        return
    models = ['fim-ode', 'odeformer'] if args.model == 'both' else [args.model]
    if args.input:
        payload = json.loads(args.input.read_text())
        args.output.mkdir(parents=True, exist_ok=True)
        results = {name: registry.predict({'model': name, **payload}) for name in models}
        (args.output / 'predictions.json').write_text(json.dumps(results, indent=2, allow_nan=False))
        print(json.dumps({'output': str(args.output), 'models': list(results)}))
    else:
        report = demo(registry, models, args.output)
        print(json.dumps({'output': str(args.output), 'models': {
            name: {k: v for k, v in result.items() if k not in ('predicted_states', 'future_times')}
            for name, result in report['models'].items()
        }}, indent=2))
        if any(result['status'] != 'ok' for result in report['models'].values()):
            raise SystemExit(1)


if __name__ == '__main__':
    main()
