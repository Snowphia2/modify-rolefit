"""Repeat the existing validated timing with runtime BLAS/cgroup evidence."""
import ctypes
import glob
import json
import os
from pathlib import Path
import time

import benchmark_parallel as bench


def cpu_stat():
    return {k: int(v) for k, v in
            (line.split() for line in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())}


def main():
    output = bench.HERE / ('scaling_diagnosis_' + time.strftime('%Y%m%d_%H%M%S'))
    output.mkdir()
    build = bench.ROOT / 'outputs/vsg_bench/envpool_build'
    manifest = json.loads((build / 'build_manifest.json').read_text())
    extension = build / manifest['extension_file']
    assert manifest['source_sha256'] == bench.native_sources()
    assert bench.sha(extension) == manifest['extension_sha256']
    Spec, _, Pool = bench.pool_types(extension)
    source = json.loads((bench.ROOT / 'openmodelica_vsg/build/marl_fault/manifest.json').read_text())
    lib = ctypes.CDLL(glob.glob(str(bench.ROOT / 'envpool_openmodelica_lab/vendor/blas/libscipy_openblas*.so'))[0])
    lib.scipy_openblas_get_config.restype = ctypes.c_char_p
    blas = dict(config=lib.scipy_openblas_get_config().decode(),
                threads=lib.scipy_openblas_get_num_threads(),
                env={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')})
    print(json.dumps({'output': str(output), 'blas': blas}), flush=True)
    rows = []
    for case, workers in enumerate((8, 16, 28, 50, 8)):
        folder = output / f'{case}_{workers}workers'
        folder.mkdir()
        before = cpu_stat()
        row = bench.measure(workers, 'steady', Spec, Pool, folder, source)
        after = cpu_stat()
        row['cgroup_delta_including_setup'] = {k: after[k] - before[k] for k in before}
        rows.append(row)
        (output / 'results.json').write_text(json.dumps({'blas': blas, 'records': rows}, indent=2))
        print(json.dumps({'case': case, 'workers': workers,
                          'throughput': row['simulated_ms_per_wall_s'],
                          'cpu_count': row['median_effective_cpu_count'],
                          'cgroup_delta': row['cgroup_delta_including_setup']}), flush=True)


if __name__ == '__main__':
    main()
