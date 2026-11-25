"""Queue a full-rollout MAPPO continuation after the active round fails.

Observe every five minutes. Leave the active process untouched, and switch only
after its final report completes. Preserve its reports and final trajectories.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from .build_fault import ROOT
from .train import dump


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--active-round',required=True)
    args=parser.parse_args();root=args.root.resolve()
    pending=root/'fullbatch_pending.json'
    dump(pending,dict(status='waiting',active_round=args.active_round,n_minibatch=1,poll_seconds=300))
    finepath=root/args.active_round/'fine/fine_policy.json'
    while True:
        # The first observation also waits, preserving the requested cadence.
        time.sleep(300)
        journal=json.loads((root/'frontier.json').read_text())
        if journal['status']=='error':
            dump(pending,dict(status='error',error=journal.get('error')))
            raise RuntimeError(journal.get('error','Frontier execution error'))
        if not finepath.exists():continue
        fine=json.loads(finepath.read_text())
        if all(row['success'] for row in fine['scenarios']):
            dump(pending,dict(status='not_triggered',reason='Active round passed full fine grid'))
            return
        if journal['status']!='complete':continue
        break
    archive=root/'before_nminibatch1';archive.mkdir(exist_ok=False)
    shutil.copy2(root/'frontier.json',archive/'frontier.json')
    for name in ('survival_frontier_results.md','survival_frontier_results.json','survival_frontier_curves'):
        source=ROOT/'reports'/name
        if source.is_dir():shutil.copytree(source,archive/name)
        elif source.exists():shutil.copy2(source,archive/name)
    # The old runner snapshots disk files at completion. Restore the versions
    # actually loaded by the still-running training process before this edit.
    snapshot=root/args.active_round/'source_snapshot'
    for source in (root/'pending_nminibatch1_source').glob('*.py'):
        shutil.copy2(source,snapshot/source.name)
    dump(snapshot/'hashes.json',{str(p.relative_to(snapshot)):hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in snapshot.rglob('*') if p.is_file() and p.name!='hashes.json'})
    # Baseline is reusable. Final policy trajectories must be regenerated.
    shutil.move(str(root/'final_final'),str(archive/'final_final'))
    for row in journal['rounds']:row.setdefault('n_minibatch',24)
    journal.setdefault('method_changes',[]).append(dict(n_minibatch=1,full_rollout_joint_transitions=12288,
        previous_checkpoint=journal['checkpoint'],trigger_round=args.active_round,epoch=time.time()))
    journal.update(status='running',round_index=0,n_minibatch=1)
    for key in ('stop_reason','finished_training_epoch','finished_epoch','report'):journal.pop(key,None)
    dump(root/'frontier.json',journal)
    dump(pending,dict(status='started',n_minibatch=1,epoch=time.time()))
    with (root/'fullbatch_frontier.log').open('w') as stream:
        result=subprocess.run([sys.executable,'-m','openmodelica_vsg.marl.run_survival_frontier',
                               '--checkpoint',journal['checkpoint'],'--output',str(root)],
                              stdout=stream,stderr=subprocess.STDOUT)
    dump(pending,dict(status='complete' if result.returncode==0 else 'error',returncode=result.returncode))
    if result.returncode:raise RuntimeError('Full-batch frontier failed; inspect fullbatch_frontier.log')


if __name__=='__main__':main()
