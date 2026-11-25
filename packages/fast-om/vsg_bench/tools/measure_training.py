"""Serial end-to-end EnvPool training timings, each in a fresh interpreter.

This measures registered training work, not control quality or isolated physics.
On-policy rollout volume stays constant across parallel grid counts.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from vsg_bench.experiment import source_hashes, write_json


def measure(source: Path, output: Path, steps: int=512, repeats: int=2,
            counts: tuple[int,...]=(1,4,16), threads: int=2, rollout_joint_steps: int=128) -> dict:
    if (steps<128 or repeats<1 or threads<1 or not counts or len(set(counts))!=len(counts)
            or any(n<1 or steps%n or rollout_joint_steps%n for n in counts)):
        raise ValueError('Budgets and rollout volume must divide every positive grid count')
    source=source.resolve();output=output.resolve();output.mkdir(parents=True,exist_ok=False)
    manifest=dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        implementation_sha256=source_hashes(),joint_steps=steps,repeats=repeats,
        parallel_grids=counts,threads=threads,rollout_joint_steps=rollout_joint_steps,
        timing='fresh_process_wall_and_trainer_wall_including_setup_updates_resets_and_checkpoint',
        numerical_library_threads=1,method_architectures='published_adapted_defaults',
        scope='execution_timing_no_effectiveness_claim')
    write_json(output/'measurement.json',manifest)
    rows=[]
    for repeat in range(repeats):
        for method in ('kang_ppo_adapted','yang_sac_adapted','mappo_stab'):
            # Reverse every other repeat to reduce fixed-order load bias.
            for n in counts if repeat%2==0 else tuple(reversed(counts)):
                target=output/f'{method}_n{n}_r{repeat}'
                module='vsg_bench.train_mappo_batch' if method=='mappo_stab' else 'vsg_bench.train_independent_batch'
                command=[sys.executable,'-m',module,str(source),'--method',method,'--steps',str(steps),
                    '--num-envs',str(n),'--num-threads',str(threads),'--seed',str(7+repeat),
                    '--batch','128','--rollout-steps',str(rollout_joint_steps//n),'--output',str(target)]
                if method=='yang_sac_adapted':command+=['--replay-capacity',str(steps)]
                env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
                started=time.monotonic()
                run=subprocess.run(command,capture_output=True,text=True,env=env)
                elapsed=time.monotonic()-started
                (output/(target.name+'.log')).write_text(run.stdout+run.stderr)
                if run.returncode:raise RuntimeError('Timing run failed: '+str(target))
                report=json.loads((target/'training_report.json').read_text())
                if report['joint_steps']!=steps:raise ValueError('Measured work budget differs')
                row=dict(method=method,num_envs=n,repeat=repeat,joint_steps=steps,
                    trainer_wall_seconds=report['wall_seconds'],process_wall_seconds=elapsed,
                    trainer_joint_steps_per_second=steps/report['wall_seconds'],
                    operating_agent_steps=report['agent_steps'],updates=len(report['updates']),
                    completed_episodes=len(report['episodes']),artifact=str(target))
                rows.append(row);write_json(output/'progress.json',dict(rows=rows))
                print(json.dumps(row),flush=True)
    summaries=[]
    for method in ('kang_ppo_adapted','yang_sac_adapted','mappo_stab'):
        for n in counts:
            runs=[row for row in rows if row['method']==method and row['num_envs']==n]
            rate=[row['trainer_joint_steps_per_second'] for row in runs]
            summaries.append(dict(method=method,num_envs=n,repeats=len(runs),
                median_trainer_joint_steps_per_second=statistics.median(rate),range_joint_steps_per_second=[min(rate),max(rate)]))
    result=dict(manifest=manifest,rows=rows,summaries=summaries,
        exclusions=['isolated_physics_acceleration','long_training_steady_state_throughput','formal_control_quality_comparison'])
    write_json(output/'report.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('source',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=512);parser.add_argument('--repeats',type=int,default=2)
    parser.add_argument('--counts',type=int,nargs='+',default=[1,4,16]);parser.add_argument('--threads',type=int,default=2)
    args=vars(parser.parse_args());args['counts']=tuple(args['counts']);measure(**args)


if __name__=='__main__':main()
