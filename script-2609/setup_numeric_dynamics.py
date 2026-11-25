"""准备独立推理环境和官方预训练权重，不启动训练。"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import requests

SOURCES = {
    'openfim': ('https://github.com/FIM4Science/OpenFIM.git', 'cee2bb53be1e8e92b73f98dfdbe3605efc9119cc'),
    'odeformer': ('https://github.com/sdascoli/odeformer.git', 'c9193012ad07a97186290b98d8290d1a177f4609'),
}
FIM_REVISION = '00875c253d025dd33fd70ae751089b1be3a7c174'


def run(*command: str) -> None:
    environment = dict(os.environ, NUMEXPR_NUM_THREADS='2')
    subprocess.run(command, check=True, env=environment)


def download_fim(runtime: Path) -> None:
    folder = 'base_model/checkpoints/best-model'
    for filename in ['config.json', 'model.safetensors']:
        target = runtime / 'weights/fim-ode' / folder / filename
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f'https://huggingface.co/FIM4Science/fim-ode/resolve/{FIM_REVISION}/{folder}/{filename}'
        # 权重先写临时文件，完整下载后再提交到目标路径。
        with requests.get(url, stream=True, timeout=(30, 120)) as response:
            response.raise_for_status()
            temporary = target.with_suffix(target.suffix + '.part')
            with temporary.open('wb') as stream:
                for chunk in response.iter_content(1024 * 1024):
                    stream.write(chunk)
            temporary.replace(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-root', type=Path, default=Path('outputs-2609/261023/numeric_dynamics_runtime'))
    parser.add_argument('--weights-only', action='store_true')
    args = parser.parse_args()
    runtime = args.runtime_root.resolve()
    runtime.mkdir(parents=True, exist_ok=True)
    if not args.weights_only:
        for name, (url, revision) in SOURCES.items():
            checkout = runtime / 'vendor' / name
            if not checkout.exists():
                run('git', 'clone', '--filter=blob:none', '--no-checkout', url, str(checkout))
                if name == 'openfim':
                    run('git', '-C', str(checkout), 'sparse-checkout', 'set', 'src')
                run('git', '-C', str(checkout), 'checkout', revision)
            actual = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
            if actual != revision:
                raise RuntimeError(f'{name}: checkout revision differs from pinned revision')
        python = runtime / '.venv/bin/python'
        if not python.exists():
            run('uv', 'venv', '--system-site-packages', str(runtime / '.venv'), '--python', sys.executable)
        run('uv', 'pip', 'install', '--python', str(python), '--no-deps',
            'torch==2.6.0+cpu', 'torchvision==0.21.0+cpu', '--index-url', 'https://download.pytorch.org/whl/cpu')
        run('uv', 'pip', 'install', '--python', str(python), '-r',
            str(Path(__file__).with_name('numeric_dynamics_requirements.txt')), '--index-url', 'https://pypi.org/simple')
        # 上游完整依赖包含训练/notebook 工具；此处只安装推理所需依赖。
        for name in SOURCES:
            run('uv', 'pip', 'install', '--python', str(python), '--no-deps', '-e', str(runtime / 'vendor' / name),
                '--index-url', 'https://pypi.org/simple')
        run('uv', 'pip', 'install', '--python', str(python), '--no-deps', '-e', 'packages/MMARL_custom',
            '--index-url', 'https://pypi.org/simple')
        run('uv', 'run', '--no-project', '--python', str(python), 'python', '-c',
            'import fim.models.ode, odeformer.model, mmarl_custom.world_models.numeric_dynamics; print("imports_ok")')
    download_fim(runtime)
    target = runtime / 'weights/odeformer.pt'
    if not target.exists():
        import gdown

        target.parent.mkdir(parents=True, exist_ok=True)
        result = gdown.download('https://drive.google.com/uc?id=1L_UZ0qgrBVkRuhg5j3BQoGxlvMk_Pm1W', str(target), quiet=False)
        if result is None:
            raise RuntimeError('Official ODEFormer checkpoint download failed')
    (runtime / 'manifest.json').write_text(json.dumps({
        'source_revisions': {k: {'url': v[0], 'commit': v[1]} for k, v in SOURCES.items()},
        'fim_huggingface_revision': FIM_REVISION, 'runtime_python': str(runtime / '.venv/bin/python'),
        'training_performed': False,
    }, indent=2))
    print(json.dumps({'runtime_root': str(runtime), 'weights_ready': True, 'runtime_checked': not args.weights_only}))


if __name__ == '__main__':
    main()
