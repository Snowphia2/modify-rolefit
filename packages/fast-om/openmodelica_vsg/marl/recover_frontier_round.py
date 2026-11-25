"""Restore an interrupted round's remaining budget, then continue frontier."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import torch
from .train import dump


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();root=args.root.resolve()
    folder=root/'band_0.70_0.80_addition3'
    old=json.loads((folder/'manifest.json').read_text())
    archive=folder/'interrupted';archive.mkdir(exist_ok=True)
    if not (archive/'checkpoint.pt').exists():
        shutil.copy2(folder/'checkpoint.pt',archive/'checkpoint.pt')
        shutil.copy2(folder/'manifest.json',archive/'manifest.json')
    saved=torch.load(archive/'checkpoint.pt',map_location='cpu',weights_only=False)
    done=saved['joint_steps'];remaining=old['args']['total_steps']-done
    output=folder/'recovery'
    if not (output/'manifest.json').exists():
        params=['--total-steps',str(remaining),'--num-envs','24','--duration-range','.7','.8',
                '--eval-grid','.7','.8','.01','--retention-durations','.3','.4','.5',
                *[str(round(.6+i*.01,2)) for i in range(11)],'--survival-only','--horizon','30',
                '--evaluation-every','8','--skip-comparators','--resume',str(archive/'checkpoint.pt'),
                '--validation',old['args']['validation'],'--output',str(output)]
        with (root/'recovery.log').open('w') as stream:
            subprocess.run([sys.executable,'-m','openmodelica_vsg.marl.train_fault',*params],
                           stdout=stream,stderr=subprocess.STDOUT,check=True)
    new=json.loads((output/'manifest.json').read_text())
    if new['status']!='completed':raise RuntimeError('Recovery run incomplete')
    old.update(status='completed',joint_steps=done+new['joint_steps'],agent_steps=(done+new['joint_steps'])*10,
               episodes=new['episodes']+sum(1 for _ in (folder/'episodes.jsonl').open()),
               cumulative_joint_steps=new['cumulative_joint_steps'],finish_reason='budget_complete_after_process_interruption',
               recovery_manifest=str(output/'manifest.json'),interrupted_checkpoint_steps=done,
               recovery_note='Weights and Adam restored; environment and RNG reset; original minibatch size retained')
    shutil.copy2(output/'checkpoint.pt',folder/'checkpoint.pt')
    dump(folder/'manifest.json',old)
    journal=json.loads((root/'frontier.json').read_text())
    with (root/'recovered_frontier.log').open('w') as stream:
        subprocess.run([sys.executable,'-m','openmodelica_vsg.marl.run_survival_frontier',
                        '--checkpoint',journal['checkpoint'],'--output',str(root)],
                       stdout=stream,stderr=subprocess.STDOUT,check=True)


if __name__=='__main__':main()
