"""Capture the toolchain and verify an RL circuit against its analytic solution."""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def command(*args: str) -> str:
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()

def main() -> None:
    build = ROOT / 'build' / 'environment'
    build.mkdir(parents=True, exist_ok=True)
    source = '''model RLCheck
  parameter Real R=2;
  parameter Real L=0.5;
  parameter Real V=10;
  Real i(start=0, fixed=true);
 equation
  L*der(i)+R*i=V;
end RLCheck;
'''
    (build / 'RLCheck.mo').write_text(source)
    script = '''loadModel(Modelica, {"4.1.0"});
getErrorString();
getVersion(Modelica);
loadFile("RLCheck.mo");
simulate(RLCheck, stopTime=2, numberOfIntervals=2000, tolerance=1e-9, method="dassl", outputFormat="csv");
getErrorString();
'''
    (build / 'check.mos').write_text(script)
    run = subprocess.run(['omc', 'check.mos'], cwd=build, text=True, capture_output=True, timeout=180)
    (build / 'omc.log').write_text(run.stdout + run.stderr)
    if run.returncode or not (build / 'RLCheck_res.csv').exists():
        raise RuntimeError(f'RL compilation failed: {run.stdout}\n{run.stderr}')
    first = np.genfromtxt(build / 'RLCheck_res.csv', delimiter=',', names=True)
    exact = 5 * (1 - np.exp(-4 * first['time']))
    error = float(np.max(np.abs(first['i'] - exact)))
    first_bytes = (build / 'RLCheck_res.csv').read_bytes()
    subprocess.run([str(build / 'RLCheck')], cwd=build, check=True, capture_output=True, timeout=60)
    repeat = (build / 'RLCheck_res.csv').read_bytes()
    report = {
        'platform': platform.platform(), 'architecture': platform.machine(),
        'os_release': Path('/etc/os-release').read_text(),
        'cpu': command('lscpu'), 'available_cpus': len(os.sched_getaffinity(0)),
        'memory': command('free', '-b'), 'python': platform.python_version(),
        'omc': command('omc', '--version'), 'compiler': command('gcc', '--version').splitlines()[0],
        'msl_requested': '4.1.0', 'msl_load_log': run.stdout,
        'python_interface': {'used': 'subprocess omc CLI',
                             'ompython_zmq': 'not used; OpenModelica refuses server mode as root'},
        'packages': {p: importlib.metadata.version(p) for p in ['OMPython','numpy','scipy','pandas','matplotlib','pytest']},
        'thread_environment': {k: os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        'rl_test': {'max_absolute_error_A':error, 'threshold_A':1e-6,
                    'repeat_byte_identical': first_bytes == repeat,
                    'result_sha256': hashlib.sha256(first_bytes).hexdigest(),
                    'passed': error < 1e-6 and first_bytes == repeat},
    }
    (ROOT / 'environment' / 'environment.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(report['rl_test'], indent=2))
    if not report['rl_test']['passed']:
        raise RuntimeError('RL smoke validation failed')

if __name__ == '__main__':
    main()
