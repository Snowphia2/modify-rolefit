"""Whole-suite fixed-controller numerical qualification against native references.

Independent case workers avoid shared simulation state. Every failed precision
attempt is retained; only a passing case may receive a qualified integration
step. This does not qualify an arbitrary learned action trajectory or EMT peaks.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import shutil
import numpy as np
from .controllers import FixedController
from .evaluate import evaluate
from .experiment import PhaseLedger, source_hashes, write_json, digest
from .specs import ScenarioSpec
from .suite import Suite, assert_disjoint
from .validate import compare


def _source_compatible(name: str, bundle: Path, current: Path) -> bool:
    """Allow only the additive GRID39-Y8 registration drift for old 39 suites.

    The qualification runtime predates the wind-map registration.  The old
    GRID39-A10 electrical and scoring implementation remains byte-identical;
    accepting any other change would weaken the qualification contract.
    """
    if digest(bundle) == digest(current):
        return True
    if name != 'specs.py':
        return False
    old = bundle.read_text()
    new = current.read_text()
    additions = (
        '"GRID39-Y8", ',
        '"GRID39-Y8",',
        "        if self.map_id=='GRID39-Y8' and self.initialization!='wind39_declared_pll_prepared':\n"
        "            raise ValueError('GRID39-Y8 registration requires wind39_declared_pll_prepared initialization')\n",
    )
    reduced = new
    for line in additions:
        reduced = reduced.replace(line, '')
    return reduced == old


def qualification_sources() -> dict:
    root=Path(__file__).resolve().parents[1]
    hashes=source_hashes()
    names=['openmodelica_vsg/ieee118/native.py','openmodelica_vsg/ieee118/modelica/Components.mo']
    for name in names: hashes['../'+name]=digest(root/name)
    return hashes


def snapshot_runtime(target: Path, expected: dict) -> None:
    root=Path(__file__).resolve().parents[1]
    shutil.copytree(root/'vsg_bench',target/'vsg_bench',ignore=shutil.ignore_patterns('__pycache__','tests'))
    for source in (root/'openmodelica_vsg').rglob('*.py'):
        destination=target/source.relative_to(root)
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,destination)
    for folder in ('openmodelica_vsg/ieee118/data','openmodelica_vsg/ieee118/modelica','openmodelica_vsg/modelica/VSG39'):
        if (root/folder).exists():
            shutil.copytree(root/folder,target/folder,ignore=shutil.ignore_patterns('*.npz','*.npy','__pycache__'))
    legacy=root/'openmodelica_vsg/build/marl_fault/manifest.json'
    if legacy.exists():
        destination=target/legacy.relative_to(root);destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(legacy,destination)
        original=json.loads(legacy.read_text())
        for row in original['scenarios'].values():
            matrix=legacy.parent/row['file']
            if digest(matrix)!=row['sha256']:raise ValueError('Original39 background matrix changed')
            shutil.copy2(matrix,destination.parent/matrix.name)
        topology=root/'openmodelica_vsg/data/extracted/topology.json'
        copied=target/topology.relative_to(root);copied.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(topology,copied)
    for name,sha in expected.items():
        path=target/'vsg_bench'/name
        if digest(path)!=sha: raise ValueError('Source changed while creating the qualification runtime snapshot')


def case_worker(spec: ScenarioSpec, output: Path, ladder: tuple[float, ...], controller: FixedController,
                frequency_hz: float, angle_deg: float, contact_time_s: float, resume: bool = False,
                native_reference: Path | None=None) -> dict:
    if output.exists() and not resume: raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=resume)
    with (output/'case.lock').open('a') as lock:
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error: raise RuntimeError('Qualification case already executing') from error
        manifest=dict(scenario=spec.to_dict(),ladder_s=list(ladder),controller=vars(controller),
                      gates=[frequency_hz,angle_deg,contact_time_s],source_sha256=qualification_sources(),
                      fast_electrical_backend='envpool')
        if native_reference is not None:
            manifest['import_native_reference']=dict(path=str(native_reference.resolve()),
                inputs_sha256={name:digest(native_reference/name) for name in reference_input_names(native_reference)})
        manifest=json.loads(json.dumps(manifest))
        path=output/'case_manifest.json'
        if path.exists() and json.loads(path.read_text())!=manifest: raise ValueError('Case qualification contract changed')
        if not path.exists(): write_json(path,manifest)
        ledger = PhaseLedger(output)
        native_dir = output/'native'
        def native():
            if native_reference is not None:
                from .tools.import_native_reference import import_reference
                return import_reference(spec,native_dir,native_reference,controller)
            if spec.map_id.startswith('GRID33'):
                from .native33 import run_native
            elif spec.map_id=='GRID39-A10':
                from .native39 import run_native
            elif spec.map_id in {'GRID39-K5','GRID9-G4'} or spec.map_id.startswith('WEAKGRID'):
                from .native_mixed39 import run_native
            else:
                from .native118 import run_native
            return run_native(spec, native_dir, controller)
        try:
            ledger.run('native', native_dir, native, ('result.json','scenario.json','signals.npz','native.csv'))
        except Exception as error:
            result=dict(status='native_invalid',scenario=spec.to_dict(),attempts=[],
                        error_type=type(error).__name__,error=str(error))
            write_json(output/'case_record.json', result)
            return result
        attempts, selected = [], None
        for index, step in enumerate(ladder):
            candidate = replace(spec, integration_s=step)
            fast_dir = output/f'fast_{index}'
            record = dict(integration_s=step, artifact=str(fast_dir))
            try:
                options=dict(electrical_backend='envpool')
                ledger.run(f'fast_{index}', fast_dir, lambda: evaluate(candidate,controller,fast_dir,
                    **options),
                           ('result.json','scenario.json','signals.npz'))
                gate_dir = output/f'gate_{index}'
                def gate():
                    gate_dir.mkdir()
                    return compare(native_dir,fast_dir,gate_dir/'gate.json',frequency_hz,angle_deg,contact_time_s)
                report = ledger.run(f'gate_{index}', gate_dir, gate, ('gate.json',))
                record.update(status='passed' if report['passed'] else 'gate_failed', gate=report,
                              gate_sha256=digest(gate_dir/'gate.json'))
                if report['passed']: selected = candidate
            except Exception as error:
                record.update(status='invalid',error_type=type(error).__name__,error=str(error))
            attempts.append(record)
            write_json(output/'attempt_history.json',dict(attempts=attempts))
            if selected is not None: break
        result=dict(status='qualified' if selected is not None else 'exhausted_precision_ladder',
            scenario=spec.to_dict(), selected_scenario=selected.to_dict() if selected else None, attempts=attempts,
            controller=vars(controller),native_artifact=str(native_dir),
            numerical_scope='fixed_registered_controller_decision_frequency_relative_angle_contact_and_outcome',
            exclusions=['arbitrary_learned_controls_not_qualified','unobserved_EMT_current_peaks_not_qualified'])
        write_json(output/'case_record.json', result)
        return result



def reference_input_names(reference: Path) -> tuple[str,...]:
    base=('scenario.json','native.csv','result.json','native.log','build/Network.mo','build/build.log')
    dependencies=tuple(str(p.relative_to(reference)) for p in sorted((reference/'build').glob('*.mo')))
    return tuple(dict.fromkeys((*base,*dependencies)))


def native_reference_index(groups: tuple[Path,...],scenarios: list[ScenarioSpec],controller: FixedController):
    """Validate upstream ledgers and resolve exact scenarios before creating output."""
    def identity(spec):
        raw=spec.to_dict();raw.pop('integration_s')
        return json.dumps(raw,sort_keys=True,allow_nan=False)
    candidates={};registered=[];needed={identity(s) for s in scenarios}
    for group in groups:
        group=group.resolve();manifest=json.loads((group/'qualification.json').read_text())
        if manifest['controller']!=vars(controller):raise ValueError('Imported qualification controller differs')
        ledger=PhaseLedger(group)
        for si,suite in enumerate(manifest['suites']):
            for ci,raw in enumerate(suite['scenarios']):
                spec=ScenarioSpec.from_dict(raw);key=identity(spec)
                if key not in needed:continue
                directory=group/f'suite_{si}'/f'case_{ci}'
                if key in candidates:raise ValueError('Native reference is ambiguous across groups')
                if f'suite_{si}/case_{ci}' not in ledger.records:
                    # PhaseLedger.run archives interrupted writable phases.
                    # A reference group is read-only, so reject before that path.
                    raise ValueError('Imported reference needs a completed upstream case ledger')
                row=ledger.run(f'suite_{si}/case_{ci}',directory,
                    lambda: (_ for _ in ()).throw(ValueError('Imported reference needs a completed upstream case ledger')),('case_record.json',))
                reference=directory/'native'
                files=reference_input_names(reference)
                if row.get('native_artifact')!=str(reference):raise ValueError('Upstream native artifact identity differs')
                candidates[key]=reference
                registered.append(dict(scenario_id=spec.scenario_id,reference=str(reference),
                    group_manifest_sha256=digest(group/'qualification.json'),inputs_sha256={n:digest(reference/n) for n in files}))
    if any(identity(spec) not in candidates for spec in scenarios):raise ValueError('Imported native reference groups do not cover all requested scenarios')
    return {spec.digest:candidates[identity(spec)] for spec in scenarios},registered


def qualify(suites: tuple[Suite, ...], output: Path, ladder: tuple[float, ...] = (.0001,.000025),
            workers: int = 2, controller: FixedController = FixedController(), resume: bool = False,
            frequency_hz: float = .001, angle_deg: float = .1, contact_time_s: float = .00011,
            native_reference_groups: tuple[Path,...]=()) -> dict:
    if not suites or type(workers) is not int or workers < 1: raise ValueError('Nonempty suites and bounded workers required')
    assert_disjoint(suites)
    scenarios = [s for suite in suites for s in suite.scenarios]
    if any(s.map_id not in {'GRID39-A10','GRID33-K2','GRID33-K2-TIE','GRID118-A54','GRID39-K5','GRID9-G4','WEAKGRID-Y2','WEAKGRID-Y4','WEAKGRID-Y8'} for s in scenarios):
        raise ValueError('Native qualification is implemented for33/118 and declared mixed39 only')
    if (not ladder or any(not np.isfinite(x) or x<=0 for x in ladder)
            or any(b>=a for a,b in zip(ladder,ladder[1:]))):
        raise ValueError('Precision ladder must strictly decrease with positive steps')
    if not np.isfinite([frequency_hz,angle_deg,contact_time_s]).all() or min(frequency_hz,angle_deg,contact_time_s)<=0:
        raise ValueError('Precision gates must be positive')
    # Validate period divisibility before producing any execution directories.
    for spec in scenarios:
        for step in ladder: replace(spec,integration_s=step)
    if any('/' in s.scenario_id or s.scenario_id in {'.','..'} for s in scenarios):
        raise ValueError('Scenario identities cannot address filesystem directories')
    references,reference_registration=native_reference_index(native_reference_groups,scenarios,controller) if native_reference_groups else ({},[])
    output=output.resolve()
    if output.exists() and not resume: raise FileExistsError(output)
    if resume and not (output/'qualification.json').is_file(): raise ValueError('Resume needs a qualification manifest')
    output.mkdir(parents=True,exist_ok=resume)
    with (output/'execution.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error: raise RuntimeError('Qualification group is already executing') from error
        manifest=dict(version=1,suites=[dict(suite_id=s.suite_id,split=s.split,scenarios=[c.to_dict() for c in s.scenarios]) for s in suites],
            ladder_s=ladder,controller=vars(controller),frequency_gate_hz=frequency_hz,angle_gate_deg=angle_deg,
            contact_time_gate_s=contact_time_s,source_sha256=qualification_sources())
        if native_reference_groups:
            manifest['native_reference_groups']=[str(p.resolve()) for p in native_reference_groups]
            manifest['native_reference_inputs']=reference_registration
        native_runtime=None
        if scenarios:
            from .envpool_build import native_sources
            root=Path(__file__).resolve().parents[1];build=root/'outputs/vsg_bench/envpool_build'
            native_runtime=json.loads((build/'build_manifest.json').read_text())
            if native_runtime['source_sha256']!=native_sources() or digest(build/native_runtime['extension_file'])!=native_runtime['extension_sha256']:
                raise ValueError('Mixed qualification requires a verified current native extension')
            manifest['envpool_extension_sha256']=native_runtime['extension_sha256']
        manifest=json.loads(json.dumps(manifest))
        path=output/'qualification.json'
        if path.exists() and json.loads(path.read_text())!=manifest: raise ValueError('Qualification manifest or implementation changed')
        if not path.exists(): write_json(path,manifest)
        bundle=output/'runtime'
        if not bundle.exists(): snapshot_runtime(bundle,manifest['source_sha256'])
        if native_runtime is not None:
            private_build=bundle/'outputs/vsg_bench/envpool_build'
            if not private_build.exists():
                private_build.mkdir(parents=True)
                shutil.copy2(build/native_runtime['extension_file'],private_build/native_runtime['extension_file'])
                shutil.copy2(build/'build_manifest.json',private_build/'build_manifest.json')
            if digest(private_build/native_runtime['extension_file'])!=manifest['envpool_extension_sha256']:
                raise ValueError('Mixed qualification frozen extension changed')
            lab=bundle/'envpool_openmodelica_lab'
            if not lab.exists():lab.symlink_to(root/'envpool_openmodelica_lab',target_is_directory=True)
            if not lab.is_symlink() or lab.resolve()!=(root/'envpool_openmodelica_lab').resolve():
                raise ValueError('Mixed qualification read-only EnvPool dependency differs')
        for name,sha in manifest['source_sha256'].items():
            if digest(bundle/'vsg_bench'/name)!=sha: raise ValueError('Qualification runtime snapshot changed')
        ledger=PhaseLedger(output)
        jobs=[]
        for si,suite in enumerate(suites):
            for ci,spec in enumerate(suite.scenarios):
                jobs.append((si,ci,spec))
        def run(job):
            si,ci,spec=job
            directory=output/f'suite_{si}'/f'case_{ci}'
            directory.parent.mkdir(exist_ok=True)
            name=f'suite_{si}/case_{ci}'
            def action():
                # Input remains outside the worker's output so a phase retry
                # can archive all interrupted evidence without deleting it.
                input_path=directory.parent/f'input_{ci}.json'
                write_json(input_path,spec.to_dict())
                command=[sys.executable,'-m','vsg_bench.qualify','--case-worker',str(input_path),'--output',str(directory),
                         '--ladder',*[str(x) for x in ladder],'--m-factor',str(controller.m_factor),'--d-factor',str(controller.d_factor),
                         '--frequency-hz',str(frequency_hz),'--angle-deg',str(angle_deg),'--contact-time',str(contact_time_s)]
                if references:command.extend(['--native-reference',str(references[spec.digest])])
                completed=subprocess.run(command,cwd=bundle,capture_output=True,text=True)
                if not directory.exists(): raise RuntimeError('Qualification worker failed before creating artifacts: '+completed.stderr[-2000:])
                (directory/'worker.log').write_text(completed.stdout+completed.stderr)
                if completed.returncode or not (directory/'case_record.json').exists():
                    raise RuntimeError('Qualification worker process failed: '+str(directory/'worker.log'))
                return json.loads((directory/'case_record.json').read_text())
            # Each case has its own ledger. The parent ledger is mutated only
            # by the coordinating thread after futures complete.
            if name in ledger.records:
                return job,ledger.run(name,directory,action,('case_record.json',)),None
            if directory.exists():
                archive=output/'interrupted';archive.mkdir(exist_ok=True)
                import uuid
                directory.rename(archive/(f'suite_{si}_case_{ci}_'+uuid.uuid4().hex))
            try:
                result=action()
                hashes={str(p.relative_to(directory)):digest(p) for p in sorted(directory.rglob('*')) if p.is_file()}
                return job,result,hashes
            except Exception as error:
                return job,dict(status='worker_invalid',scenario=spec.to_dict(),error_type=type(error).__name__,error=str(error)),None
        records={}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            from concurrent.futures import as_completed
            futures=[pool.submit(run,job) for job in jobs]
            for future in as_completed(futures):
                job,result,hashes=future.result()
                si,ci,_=job;name=f'suite_{si}/case_{ci}'
                records[name]=result
                if hashes is not None:
                    ledger.records[name]=dict(result=result,sha256=hashes)
                    write_json(ledger.path,ledger.records)
                write_json(output/'progress.json',dict(requested_cases=len(jobs),completed_cases=len(records),
                    qualified_cases=sum(r['status']=='qualified' for r in records.values()),cases=records))
        summaries=[]
        for si,suite in enumerate(suites):
            rows=[records[f'suite_{si}/case_{ci}'] for ci in range(len(suite.scenarios))]
            complete=all(r['status']=='qualified' for r in rows)
            target=output/f'suite_{si}'/'qualified_suite.json'
            if complete:
                write_json(target,dict(suite_id=suite.suite_id+'_numerically_qualified',split=suite.split,
                    scenarios=[r['selected_scenario'] for r in rows]))
            summaries.append(dict(suite_id=suite.suite_id,split=suite.split,requested_cases=len(rows),
                qualified_cases=sum(r['status']=='qualified' for r in rows),complete=complete,
                qualified_suite=str(target) if complete else None,cases=rows))
        report=dict(suites=summaries,requested_cases=len(jobs),qualified_cases=sum(r['status']=='qualified' for r in records.values()),
            complete=all(s['complete'] for s in summaries),controller=vars(controller),
            scope='fixed_controller_native_decision_trace_numerical_qualification',
            no_claim_about='arbitrary_learned_action_envelope_or_EMT_peak_current')
        write_json(output/'qualification_report.json',report)
        return report


def load_qualified_suites(output: Path) -> tuple[Suite, ...]:
    """Verify evidence and current physical/scoring sources before consumption."""
    manifest=json.loads((output/'qualification.json').read_text())
    report=json.loads((output/'qualification_report.json').read_text())
    if not report['complete']: raise ValueError('Qualification group is incomplete')
    if report['controller']!=manifest['controller']: raise ValueError('Qualification controller identity differs')
    bundle=output/'runtime'
    if 'envpool_extension_sha256' in manifest:
        from .envpool_build import native_sources
        build=Path(__file__).resolve().parents[1]/'outputs/vsg_bench/envpool_build'
        native=json.loads((build/'build_manifest.json').read_text())
        if native['source_sha256']!=native_sources() or digest(build/native['extension_file'])!=manifest['envpool_extension_sha256']:
            raise ValueError('Current mixed native extension differs from qualification')
    for name,sha in manifest['source_sha256'].items():
        if digest(bundle/'vsg_bench'/name)!=sha: raise ValueError('Qualified runtime source changed')
    ledger=PhaseLedger(output)
    from .checkpoint_state import electrical_source_hashes
    current_root=Path(__file__).resolve().parents[1]
    loaded=[]
    for si,raw in enumerate(manifest['suites']):
        scenarios=[ScenarioSpec.from_dict(s) for s in raw['scenarios']]
        physical=set()
        for spec in scenarios: physical.update(electrical_source_hashes(spec.map_id))
        physical.update('vsg_bench/'+n for n in ('metrics.py','validate.py','termination.py','controllers.py','native33.py','native118.py','native_sampling.py'))
        if manifest.get('native_reference_groups'):
            physical.add('vsg_bench/tools/import_native_reference.py')
        physical.update(('openmodelica_vsg/ieee118/native.py','openmodelica_vsg/ieee118/modelica/Components.mo'))
        for name in physical:
            bundled = bundle/name
            if not _source_compatible(name.removeprefix('vsg_bench/'), bundled, current_root/name): raise ValueError('Current electrical/scoring implementation differs from qualification')
        selected=[]
        for ci,spec in enumerate(scenarios):
            directory=output/f'suite_{si}'/f'case_{ci}'
            row=ledger.run(f'suite_{si}/case_{ci}',directory,lambda: (_ for _ in ()).throw(ValueError('Missing qualification ledger entry')),('case_record.json',))
            if row['status']!='qualified' or row['controller']!=manifest['controller'] or row['scenario']!=json.loads(json.dumps(spec.to_dict())): raise ValueError('Case qualification identity/status differs')
            passed=row['attempts'][-1]
            if passed['status']!='passed' or not passed['gate']['passed']: raise ValueError('Case has no passing gate')
            gate=passed['gate']
            if (passed['integration_s'] not in manifest['ladder_s']
                    or gate['frequency_gate_hz']!=manifest['frequency_gate_hz']
                    or gate['angle_gate_deg']!=manifest['angle_gate_deg']
                    or gate['actual_contact_time_gate_s']!=manifest['contact_time_gate_s']):
                raise ValueError('Qualified step or gate thresholds differ from manifest')
            expected=json.loads(json.dumps(replace(spec,integration_s=passed['integration_s']).to_dict()))
            if row['selected_scenario']!=expected: raise ValueError('Qualified precision changed electrical/task fields')
            selected.append(expected)
        path=output/f'suite_{si}'/'qualified_suite.json'
        raw_suite=json.loads(path.read_text())
        if raw_suite!=dict(suite_id=raw['suite_id']+'_numerically_qualified',split=raw['split'],scenarios=selected):
            raise ValueError('Published qualified suite differs from passing cases')
        loaded.append(Suite.read(path))
    return tuple(loaded)


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('suites',type=Path,nargs='*')
    parser.add_argument('--case-worker',type=Path)
    parser.add_argument('--native-reference',type=Path,help='Case worker only: completed reference requiring exact generated-equation match')
    parser.add_argument('--native-reference-group',type=Path,action='append',default=[],help='Complete upstream native evidence, never substitutes new fast precision gates')
    parser.add_argument('--resume-manifest',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--ladder',type=float,nargs='+',default=[.0001,.000025])
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--m-factor',type=float,default=1.)
    parser.add_argument('--d-factor',type=float,default=1.)
    parser.add_argument('--frequency-hz',type=float,default=.001)
    parser.add_argument('--angle-deg',type=float,default=.1)
    parser.add_argument('--contact-time',type=float,default=.00011)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.native_reference is not None and not args.case_worker:parser.error('--native-reference is supported only for an explicit case worker')
    if args.case_worker and args.native_reference_group:parser.error('Reference groups are accepted by the whole-suite coordinator only')
    if args.resume_manifest:
        manifest=json.loads((args.resume_manifest/'qualification.json').read_text())
        saved_suites=tuple(Suite(s['suite_id'],s['split'],tuple(ScenarioSpec.from_dict(c) for c in s['scenarios'])) for s in manifest['suites'])
        result=qualify(saved_suites,args.resume_manifest,ladder=tuple(manifest['ladder_s']),workers=args.workers,
            controller=FixedController(**manifest['controller']),resume=True,frequency_hz=manifest['frequency_gate_hz'],
            angle_deg=manifest['angle_gate_deg'],contact_time_s=manifest['contact_time_gate_s'],
            native_reference_groups=tuple(Path(p) for p in manifest.get('native_reference_groups',[])))
        print(json.dumps({k:result[k] for k in ('complete','requested_cases','qualified_cases')}))
        if not result['complete']:raise SystemExit(1)
        return
    controller=FixedController(args.m_factor,args.d_factor)
    options=dict(ladder=tuple(args.ladder),controller=controller,frequency_hz=args.frequency_hz,
                 angle_deg=args.angle_deg,contact_time_s=args.contact_time,resume=args.resume)
    if args.case_worker:
        result=case_worker(ScenarioSpec.read(args.case_worker),args.output,native_reference=args.native_reference,**options)
        print(json.dumps(dict(status=result['status'])))
    else:
        result=qualify(tuple(Suite.read(p) for p in args.suites),args.output,workers=args.workers,
            native_reference_groups=tuple(args.native_reference_group),**options)
        print(json.dumps({k:result[k] for k in ('complete','requested_cases','qualified_cases')}))
        if not result['complete']:raise SystemExit(1)


if __name__=='__main__':main()
