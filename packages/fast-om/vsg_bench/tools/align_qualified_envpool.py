"""Verify qualified suites, execute EnvPool, then apply the strict migration gate."""
from __future__ import annotations
import argparse
import fcntl
import json
from pathlib import Path
from vsg_bench.controllers import FixedController
from vsg_bench.envpool_alignment import align
from vsg_bench.experiment import PhaseLedger,digest,source_hashes,write_json
from vsg_bench.qualify import load_qualified_suites
from vsg_bench.suite import run_suite


def run(qualification: Path,output: Path,threads: int=2,resume: bool=False) -> dict:
    qualification=qualification.resolve();output=output.resolve()
    suites=load_qualified_suites(qualification)
    if type(threads) is not int or threads<1:raise ValueError('Positive EnvPool threads required')
    if output.exists() and not resume:raise FileExistsError(output)
    if resume and not (output/'registration.json').is_file():raise ValueError('Resume needs alignment registration')
    output.mkdir(parents=True,exist_ok=resume)
    with (output/'execution.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error:raise RuntimeError('Alignment already executing') from error
        registration=dict(qualification=str(qualification),qualification_sha256={n:digest(qualification/n)
            for n in ('qualification.json','qualification_report.json','ledger.json')},
            source_sha256=source_hashes(),threads=threads,
            suites=[dict(suite_id=s.suite_id,split=s.split,scenarios=[c.to_dict() for c in s.scenarios]) for s in suites])
        path=output/'registration.json'
        registration=json.loads(json.dumps(registration))
        if path.exists() and json.loads(path.read_text())!=registration:raise ValueError('Alignment registration changed')
        if not path.exists():write_json(path,registration)
        manifest=json.loads((qualification/'qualification.json').read_text())
        controller=FixedController(**manifest['controller'])
        ledger=PhaseLedger(output);groups=[]
        for i,suite in enumerate(suites):
            references=output/f'reference_{i}'
            def link_references():
                references.mkdir()
                for j,scenario in enumerate(suite.scenarios):
                    row=json.loads((qualification/f'suite_{i}/case_{j}/case_record.json').read_text())
                    target=Path(row['attempts'][-1]['artifact'])
                    (references/scenario.scenario_id).symlink_to(target,target_is_directory=True)
                write_json(references/'references.json',dict(qualified_scenarios=[c.digest for c in suite.scenarios]))
                return dict(status='verified_readonly_reference_links')
            ledger.run(f'reference_{i}',references,link_references,('references.json',))
            for j,scenario in enumerate(suite.scenarios):
                row=json.loads((qualification/f'suite_{i}/case_{j}/case_record.json').read_text())
                link=references/scenario.scenario_id
                if not link.is_symlink() or link.resolve()!=Path(row['attempts'][-1]['artifact']).resolve():
                    raise ValueError('Qualified reference link identity changed')
            candidate=output/f'envpool_{i}'
            evaluated=ledger.run(f'envpool_{i}',candidate,
                lambda:run_suite(suite,controller,candidate,electrical_backend='envpool',envpool_threads=threads),
                ('suite.json','aggregate.json'))
            gate=output/f'alignment_{i}'
            result=ledger.run(f'alignment_{i}',gate,lambda:align(suite,references,candidate,gate),('alignment_report.json',))
            groups.append(dict(split=suite.split,suite_id=suite.suite_id,invalid_count=evaluated['invalid_count'],
                passed=result['passed'],requested_cases=result['requested_cases'],passed_cases=result['passed_cases'],artifact=str(gate)))
            write_json(output/'progress.json',dict(groups=groups))
        report=dict(qualification=str(qualification),groups=groups,
            passed=all(g['passed'] and not g['invalid_count'] for g in groups),
            requested_cases=sum(g['requested_cases'] for g in groups),passed_cases=sum(g['passed_cases'] for g in groups),
            scope='qualified_fixed_controller_complete_recorded_EnvPool_traces',
            exclusions=['arbitrary_learned_actions','unobserved_EMT_peak_current'])
        write_json(output/'report.json',report);return report


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('qualification',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--threads',type=int,default=2);parser.add_argument('--resume',action='store_true')
    result=run(**vars(parser.parse_args()));print(json.dumps(result,indent=2))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
