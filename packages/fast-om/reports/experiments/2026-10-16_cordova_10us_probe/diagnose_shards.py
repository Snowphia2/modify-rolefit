"""Isolate BLAS allocation locks across processes; retain native physics binary."""
import json
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import time

import benchmark_parallel as bench


def worker(connection, cpus, phase, extension):
    os.sched_setaffinity(0, cpus)
    Spec, _, Pool = bench.pool_types(Path(extension))
    source = json.loads((bench.ROOT / 'openmodelica_vsg/build/marl_fault/manifest.json').read_text())
    baseline = bench.np.stack([source['baseline_M'], source['baseline_D']], axis=-1)
    n = len(cpus)
    action = bench.np.broadcast_to(baseline, (n, 10, 2)).copy()
    pool = Pool(Spec(Spec.gen_config(
        model_file=str(bench.HERE / f'original39_{phase}_0.00001000.bin'),
        num_envs=n, num_threads=n, batch_size=n, thread_affinity_offset=cpus[0],
        h=1e-5, dt=.01, fault_on=.05 if phase == 'fault' else 10.,
        duration=.05 if phase == 'fault' else 0.)))
    try:
        # Warm up and reset before joining the parent's timed rounds.
        pool.reset()
        for _ in range(20):
            pool.step(action)
        pool.reset()
        connection.send({'ready': True, 'cpus': cpus})
        while connection.recv() == 'run':
            begin = time.process_time()
            for tick in range(20):
                _, _, term, trunc, info = pool.step(action)
                assert not bench.np.any(term | trunc | info['solver_error'])
                for key in ('frequency', 'theta', 'power', 'voltage', 'x'):
                    assert bench.np.isfinite(info[key]).all()
                assert bench.np.allclose(info['time'], (tick + 1) * .01, rtol=0, atol=1e-9)
            cpu = time.process_time() - begin
            errors = {}
            for key in ('frequency', 'theta', 'power', 'voltage', 'actual_open'):
                with bench.np.load(bench.HERE / f'trace_{phase}_{key}.npz') as ref:
                    expected = ref['h10us'][-1, 0]
                errors[key] = float(bench.np.max(bench.np.abs(info[key] - expected)))
                assert errors[key] == 0., (key, errors[key])
            connection.send({'cpu_s': cpu, 'errors': errors})
            pool.reset()
            connection.send('reset_done')
    finally:
        pool.close()
        connection.close()


def main():
    output = bench.HERE / ('sharded_diagnosis_' + time.strftime('%Y%m%d_%H%M%S'))
    output.mkdir()
    build = bench.ROOT / 'outputs/vsg_bench/envpool_build'
    manifest = json.loads((build / 'build_manifest.json').read_text())
    extension = build / manifest['extension_file']
    assert manifest['source_sha256'] == bench.native_sources()
    assert bench.sha(extension) == manifest['extension_sha256']
    # 50 different physical CPUs, same CPU IDs as the single-process baseline.
    groups = [list(range(start, min(start + 8, 50))) for start in range(0, 50, 8)]
    context = mp.get_context('spawn')
    records = []
    for phase in ('steady', 'fault'):
        processes, connections = [], []
        for cpus in groups:
            parent, child = context.Pipe()
            proc = context.Process(target=worker, args=(child, cpus, phase, str(extension)))
            proc.start()
            child.close()
            connections.append(parent)
            processes.append(proc)
        try:
            for conn in connections:
                assert conn.poll(90), 'Worker startup timeout'
                assert conn.recv()['ready']
            times, cpu_times = [], []
            for repeat in range(3):
                start = time.perf_counter()
                for conn in connections:
                    conn.send('run')
                results = []
                for conn in connections:
                    assert conn.poll(90), 'Worker result timeout'
                    results.append(conn.recv())
                elapsed = time.perf_counter() - start
                times.append(elapsed)
                cpu_times.append(sum(r['cpu_s'] for r in results))
                for conn in connections:
                    assert conn.recv() == 'reset_done'
                print(json.dumps({'phase': phase, 'repeat': repeat, 'wall_s': elapsed,
                                  'simulated_ms_per_wall_s': 10000 / elapsed,
                                  'effective_cpu_count': cpu_times[-1] / elapsed}), flush=True)
            median = statistics.median(times)
            records.append({'phase': phase, 'processes': len(groups), 'workers': 50,
                            'groups': groups, 'wall_s': times, 'cpu_s': cpu_times,
                            'median_wall_s': median, 'simulated_ms_per_wall_s': 10000 / median,
                            'wall_s_per_1000_simulated_s': median * 100,
                            'endpoint_errors': results[0]['errors']})
        finally:
            for conn in connections:
                conn.send('stop')
            for proc in processes:
                proc.join(30)
                assert proc.exitcode == 0, proc.exitcode
            for conn in connections:
                conn.close()
        (output / 'results.json').write_text(json.dumps({
            'extension_sha256': bench.sha(extension),
            'scope': 'Original39 10us; process-sharded EnvPool; no production changes',
            'timing': 'parent wall clock includes IPC, steps, finite checks, endpoint equality checks; setup/reset excluded',
            'records': records}, indent=2))
    print(str(output), flush=True)


if __name__ == '__main__':
    main()
