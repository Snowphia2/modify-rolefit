"""Persistent 0.1s curriculum, with an initial budget and three additions."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from .network import ROOT, dump
from .train import duration_grid
from .validate import fingerprints

BUDGETS = [600000, 600000, 1200000, 2400000]


def evaluation_durations(state, high):
    selected = state.get('initial_eval_durations')
    if selected is None:
        return duration_grid(0, high)
    initial_high = state['initial_range'][1]
    # The broad initial interval retains exactly its chosen probes. All later
    # bands retain their complete 0.01s grids, including previously passed bands.
    return sorted(set(selected + (duration_grid(initial_high, high) if high > initial_high else [])))


def run(module, arguments, log):
    with log.open('w') as stream:
        result = subprocess.run([sys.executable, '-m', f'openmodelica_vsg.ieee118.{module}', *map(str, arguments)], stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode: raise RuntimeError(f'{module} exited {result.returncode}; diagnostic: {log}')


def write_report(output, state):
    lines = ['# IEEE118 MAPPO 区间课程记录', '',
             '　　实验使用独立 IEEE118 三相 VSG 网络，故障位于 '+str(state['fault_buses'])+' 号母线。课程每次增加 0.1 秒，训练时长在区间内按 100 μs 时钟均匀采样，评估间隔为 0.01 秒。', '',
             '　　首次预算为 60 万联合步。失败后依次追加 60 万、120 万和 240 万联合步。同一区间三轮追加仍失败，结束课程。数值或程序错误记为执行错误，不计入学习失败轮数。', '',
             '　　当前状态：'+state['status']+'。累计完成 '+str(sum(r['actual_steps'] for r in state['rounds']))+' 个新增联合步。冻结策略采用全过程 100 μs 积分验收。起始区间评估点为 '+str(state.get('initial_eval_durations') or '完整0.01秒网格')+'；后续区间按0.01秒网格评估并保留历史评估点。', '',
             '| 区间秒 | 轮次 | 新增联合步 | 精细网格全部通过 | 失败时长秒 |',
             '|---|---:|---:|---|---|']
    for row in state['rounds']:
        lines.append(f"| {row['low']:.2f}–{row['high']:.2f} | {row['round_index']} | {row['actual_steps']} | {row['fine_pass']} | {row['failed_durations']} |")
    lines.extend(['', '　　结论范围限于固定潮流初态、固定短路位置和单一训练种子。IEEE118 潮流数据没有提供此处使用的 VSG 动态参数和零序参数。当前结果不能推广为标准同步发电机 IEEE118 的稳定边界。', ''])
    (output/'report.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path, default=ROOT/'results/curriculum_seed7')
    parser.add_argument('--validation', type=Path, default=ROOT/'results/validation/gate.json')
    parser.add_argument('--start', type=float, default=0.); parser.add_argument('--survival-only', action='store_true')
    parser.add_argument('--initial-high', type=float, help='Upper endpoint for the first wider uniform reset interval')
    parser.add_argument('--resume', type=Path, help='Qualified policy/optimizer checkpoint for a new curriculum')
    parser.add_argument('--initial-eval-durations', type=float, nargs='+', help='Only these points qualify the initial interval; later bands use 0.01s grids')
    args = parser.parse_args(); output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    gate = json.loads(args.validation.read_text())
    if not gate['gate_pass'] or gate['source_hashes'] != fingerprints(): raise RuntimeError('Current source does not pass IEEE118 validation')
    path = output/'frontier.json'
    if path.exists(): state = json.loads(path.read_text())
    else:
        high = args.initial_high if args.initial_high is not None else round(args.start+.1, 2)
        if high <= args.start: raise ValueError('Initial upper endpoint must exceed start')
        duration_grid(args.start, high)
        if args.initial_eval_durations is not None:
            if any(not math.isfinite(v) or v < args.start or v > high for v in args.initial_eval_durations):
                raise ValueError('Initial evaluation points must lie within the first training interval')
        if args.resume and not args.resume.is_file(): raise FileNotFoundError(args.resume)
        state = dict(status='running', low=args.start, high=high, round_index=0, checkpoint=str(args.resume.resolve()) if args.resume else None,
                     initial_range=[args.start,high],
                     initial_eval_durations=args.initial_eval_durations,
                     fault_buses=gate['fault_buses'], source_hashes=fingerprints(), survival_only=args.survival_only,
                     budget_schedule=BUDGETS, rounds=[], promotions=[], started_epoch=time.time(), pid=os.getpid())
        snapshot = output/'source_snapshot'; snapshot.mkdir(exist_ok=True)
        for source in ROOT.glob('*.py'): (snapshot/source.name).write_bytes(source.read_bytes())
        for subfolder in ('modelica', 'data'):
            target = snapshot/subfolder; target.mkdir(exist_ok=True)
            for source in (ROOT/subfolder).iterdir():
                if source.is_file(): (target/source.name).write_bytes(source.read_bytes())
        dump(path, state)
    if state['status'] == 'complete': return
    if state['source_hashes'] != fingerprints() or state['survival_only'] != args.survival_only: raise RuntimeError('Journal source/config changed')
    state.update(status='running', pid=os.getpid()); dump(path, state); write_report(output, state)
    try:
        while True:
            low, high, index = state['low'], state['high'], state['round_index']
            folder = output/f'band_{low:.2f}_{high:.2f}_round{index}'
            if not (folder/'manifest.json').exists():
                arguments = ['--output',folder,'--validation',args.validation.resolve(),'--duration-range',low,high,
                             '--total-steps',BUDGETS[index],'--eval-durations',*evaluation_durations(state,high)]
                if state['checkpoint']: arguments.extend(['--resume',state['checkpoint']])
                if args.survival_only: arguments.append('--survival-only')
                print(json.dumps(dict(event='training_start', low=low, high=high, round_index=index, budget=BUDGETS[index])),flush=True)
                run('train', arguments, output/f'{folder.name}.log')
            manifest = json.loads((folder/'manifest.json').read_text())
            if manifest['status'] != 'completed': raise RuntimeError(f'Incomplete stage requires inspection: {folder}')
            fine_file = folder/'fine/fine_policy.json'
            if not fine_file.exists():
                arguments = ['--checkpoint',folder/'checkpoint.pt','--output',folder/'fine','--h',.0001,
                             '--fault-buses',*state['fault_buses'],'--label','fine_policy','--durations',*evaluation_durations(state,high)]
                run('evaluate',arguments,output/f'{folder.name}_fine.log')
            fine = json.loads(fine_file.read_text()); passed = all(row['success'] for row in fine['scenarios'])
            record = dict(low=low,high=high,round_index=index,requested_steps=BUDGETS[index],actual_steps=manifest['joint_steps'],
                          folder=str(folder),fine_pass=passed,failed_durations=[r['duration_s'] for r in fine['scenarios'] if not r['success']],
                          checkpoint_sha256=hashlib.sha256((folder/'checkpoint.pt').read_bytes()).hexdigest())
            state['rounds'].append(record); state['checkpoint']=str(folder/'checkpoint.pt')
            if passed:
                state['promotions'].append(record); state['low']=high;state['high']=round(high+.1,2);state['round_index']=0
            elif index < 3: state['round_index']=index+1
            else:
                state.update(status='complete',stop_reason='initial_and_three_additional_budgets_failed',finished_epoch=time.time())
            dump(path,state);write_report(output,state);print(json.dumps(dict(event='round_complete',**record)),flush=True)
            if state['status']=='complete':
                # Final matched grid of defaults, final policy, and fixed high damping.
                run('evaluate',['--output',output/'final_baseline','--h',.0001,'--fault-buses',*state['fault_buses'],
                                '--durations',*evaluation_durations(state,high)],output/'final_baseline.log')
                run('evaluate',['--output',output/'final_policy','--h',.0001,'--fault-buses',*state['fault_buses'],
                                '--checkpoint',state['checkpoint'],'--label','final_policy','--durations',*evaluation_durations(state,high)],output/'final_policy.log')
                run('evaluate',['--output',output/'final_fixed_high_D','--h',.0001,'--fault-buses',*state['fault_buses'],
                                '--fixed-high-d','--label','fixed_high_D','--durations',*evaluation_durations(state,high)],output/'final_fixed_high_D.log')
                state['final_comparison_completed']=True;dump(path,state);write_report(output,state);return
    except Exception as error:
        state.update(status='error',error=str(error));dump(path,state);write_report(output,state);raise


if __name__ == '__main__': main()
