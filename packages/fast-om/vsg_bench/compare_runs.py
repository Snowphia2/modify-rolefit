"""Paired, raw-trace-rescored baseline reports; failures remain in the table.

Each root is a run_suite output for the same evaluation protocol. One report
compares one frozen run per method. Scenario bootstrap intervals describe the
variation across this fixed list, never variability across training seeds.
"""
from __future__ import annotations
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from .metrics import Trace,score
from .specs import ScenarioSpec
from .suite import Suite,summarize
from .provenance import save_provenance


def protocol(spec: ScenarioSpec) -> dict:
    data=spec.to_dict()
    for key in ('scenario_id','provenance','assumptions','integration_s'):data.pop(key)
    return data


def read_run(root: Path) -> tuple[Suite,dict]:
    suite=Suite.read(root/'suite.json')
    rows={}
    controller=None
    for spec in suite.scenarios:
        directory=root/spec.scenario_id
        recorded=ScenarioSpec.read(directory/'scenario.json')
        if recorded.to_dict()!=spec.to_dict():raise ValueError('Artifact scenario differs from suite manifest')
        invalid=directory/'invalid.json'
        result_path=directory/'result.json'
        if invalid.exists():
            if result_path.exists():raise ValueError('Artifact contains both invalid and result records')
            rows[spec.split_digest]=dict(scenario_id=spec.scenario_id,status='invalid',
                invalid=json.loads(invalid.read_text()),artifact=str(directory.resolve()))
            continue
        if not result_path.exists():raise ValueError(f'Missing result for {spec.scenario_id}')
        result=json.loads(result_path.read_text())
        identity=json.dumps([result['controller'],result.get('checkpoint_sha256'),result['backend']],sort_keys=True)
        if controller is None:controller=identity
        elif identity!=controller:raise ValueError('A method run changes controller/checkpoint/backend across cases')
        with np.load(directory/'signals.npz') as data:
            trace=Trace(data['time'],data['frequency'],data['theta'],data['power'],
                data.get('voltage'),data.get('source_current_rms_a'),data.get('fault_active'),data.get('active_agents'))
        if trace.time[-1]<spec.task.end_s-1e-8 and result['first_slip_s'] is None and result.get('safety_pass',True):
            raise ValueError('Incomplete artifact has no recorded physical failure')
        cleared=True
        fault=next((e for e in spec.events if e.kind=='three_phase_ground_fault'),None)
        if fault:
            contacts=[r for r in result.get('event_log',[]) if r.get('event_id')==fault.event_id and 'actual_open_s' in r]
            opened=contacts[0]['actual_open_s'] if len(contacts)==1 else result.get('native_open_s')
            if opened is None or len(opened)!=3:raise ValueError('Fault artifact lacks actual three-phase open times')
            cleared=min(opened)>=0
        metrics=score(trace,spec.task,result['start_s'],result['first_slip_s'],cleared)
        provenance=json.loads((directory/'provenance.json').read_text())
        data_key=('vsg_bench/data/matpower/case33bw.m' if spec.map_id.startswith('GRID33') else
                  'openmodelica_vsg/ieee118/data/case118.m' if spec.map_id=='GRID118-A54' else
                  'openmodelica_vsg/build/marl_fault/manifest.json')
        expected=provenance['source_sha256'][data_key]
        if hashlib.sha256((directory/'source_snapshot'/data_key).read_bytes()).hexdigest()!=expected:
            raise ValueError('Map data snapshot hash differs')
        dynamic_keys=(('vsg_bench/grid33.py','vsg_bench/backends.py','vsg_bench/units.py') if spec.map_id.startswith('GRID33')
                      else ('openmodelica_vsg/ieee118/network.py','openmodelica_vsg/ieee118/plant.py',
                            'vsg_bench/events118.py','vsg_bench/backends.py') if spec.map_id=='GRID118-A54'
                      else ('openmodelica_vsg/marl/fault_plant.py','vsg_bench/backends.py'))
        dynamic={}
        for key in dynamic_keys:
            digest=provenance['source_sha256'][key]
            if hashlib.sha256((directory/'source_snapshot'/key).read_bytes()).hexdigest()!=digest:
                raise ValueError('Dynamic implementation snapshot hash differs')
            dynamic[key]=digest
        rows[spec.split_digest]=dict(scenario_id=spec.scenario_id,status='scored',metrics=metrics,
            protocol=protocol(spec),integration_s=spec.integration_s,controller=json.loads(identity),
            map_data_sha256=expected,artifact=str(directory.resolve()),
            dynamic_source_sha256=dynamic,
            raw_signals_sha256=hashlib.sha256((directory/'signals.npz').read_bytes()).hexdigest(),
            result_sha256=hashlib.sha256(result_path.read_bytes()).hexdigest(),
            provenance_sha256=hashlib.sha256((directory/'provenance.json').read_bytes()).hexdigest())
    return suite,rows


def scenario_interval(delta: np.ndarray,rng: np.random.Generator,repeats: int) -> dict:
    if len(delta)==0:return dict(mean=None,ci95=None,n=0)
    mean=float(delta.mean())
    if len(delta)<2:return dict(mean=mean,ci95=None,n=len(delta))
    boot=np.empty(repeats)
    for k in range(repeats):boot[k]=delta[rng.integers(len(delta),size=len(delta))].mean()
    return dict(mean=mean,ci95=np.quantile(boot,[.025,.975]).tolist(),n=len(delta))


def compare_runs(runs: dict[str,Path],output: Path,reference: str,bootstrap: int=2000,seed: int=7) -> dict:
    if len(runs)<2 or reference not in runs or bootstrap<1:raise ValueError('Comparison needs reference and at least two named runs')
    loaded={name:read_run(root) for name,root in runs.items()}
    first=loaded[reference][0]
    keys={s.split_digest for s in first.scenarios}
    protocols={s.split_digest:protocol(s) for s in first.scenarios}
    for suite,rows in loaded.values():
        if suite.split!=first.split or set(rows)!=keys:raise ValueError('Methods must evaluate the same split and electrical cases')
        for spec in suite.scenarios:
            if protocol(spec)!=protocols[spec.split_digest]:raise ValueError('Methods have different task thresholds/horizons/decision periods')
    table=[];summaries={};differences={};rng=np.random.default_rng(seed)
    for name,(suite,rows) in loaded.items():
        valid=[r['metrics'] for r in rows.values() if r['status']=='scored']
        summary=summarize(valid) if valid else dict(scenarios=0,recovered_rate=None,survived_rate=None)
        summary.update(requested_scenarios=len(keys),invalid_count=len(keys)-len(valid),
                       coverage_rate=len(valid)/len(keys),rate_denominator='valid_scored_scenarios')
        summaries[name]=summary
        for spec in first.scenarios:
            key=spec.split_digest;row=rows[key]
            entry=dict(method=name,scenario_id=spec.scenario_id,split_digest=key,status=row['status'],artifact=row['artifact'])
            if row['status']=='scored':
                r=row['metrics']
                entry.update(survived=r['survived'],recovered=r['recovered'],reason=r['reason'],
                    settled_time_s=r['settled_time_s'],restricted_time_s=r['settled_time_s'] if r['recovered'] else r['censoring_horizon_s'],
                    abnormal_observed_time_s=r['abnormal_time_s'],observed_end_s=r['end_s'],
                    frequency_ise_hz2_s=r['frequency_ise_hz2_s'],max_frequency_error_hz=r['max_frequency_error_hz'])
            else:entry['invalid']=row['invalid']
            table.append(entry)
        if name==reference:continue
        pair_metrics={k:[] for k in ('recovery_rate_delta','survival_rate_delta','restricted_time_delta_s')}
        invalid_pairs=[]
        for key in sorted(keys):
            left=loaded[reference][1][key];right=rows[key]
            if left['status']!='scored' or right['status']!='scored':
                invalid_pairs.append(protocols[key]);continue
            if left['map_data_sha256']!=right['map_data_sha256']:raise ValueError('Methods use different map data snapshots')
            if left['dynamic_source_sha256']!=right['dynamic_source_sha256']:raise ValueError('Methods use different dynamic implementation snapshots')
            a,b=left['metrics'],right['metrics']
            pair_metrics['recovery_rate_delta'].append(int(b['recovered'])-int(a['recovered']))
            pair_metrics['survival_rate_delta'].append(int(b['survived'])-int(a['survived']))
            ta=a['settled_time_s'] if a['recovered'] else a['censoring_horizon_s']
            tb=b['settled_time_s'] if b['recovered'] else b['censoring_horizon_s']
            pair_metrics['restricted_time_delta_s'].append(tb-ta)
        differences[name]=dict(reference=reference,invalid_pair_count=len(invalid_pairs),
            comparison_qualified=not invalid_pairs,
            qualification_scope="complete_valid_pairs_matched_protocol_and_dynamic_sources_not_native_gates_or_training_fairness",
            **{k:scenario_interval(np.array(v,float),rng,bootstrap) for k,v in pair_metrics.items()})
    output.mkdir(parents=True,exist_ok=False)
    digest=hashlib.sha256(json.dumps(protocols,sort_keys=True).encode()).hexdigest()
    save_provenance(output,digest)
    report=dict(split=first.split,scenarios=len(keys),summaries=summaries,paired_differences=differences,
        bootstrap_seed=seed,bootstrap_repeats=bootstrap,
        interval_scope='scenario_resampling_of_this_fixed_list_not_training_seed_confidence',
        failure_time_rule='unrecovered_cases_use_requested_deadline_horizon',
        invalid_rule='retained_with_coverage_report_comparison_unqualified_if_any_invalid_pair',
        abnormal_time_scope='observed_until_failure_or_deadline_not_used_alone_to_rank_failed_controllers',
        fidelity='single_run_per_method_explicit_information_and_modeling_differences_need_separate_audit',
        artifacts={name:list(rows.values()) for name,(_,rows) in loaded.items()})
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    fields=('method','scenario_id','split_digest','status','survived','recovered','reason','settled_time_s',
            'restricted_time_s','abnormal_observed_time_s','observed_end_s','frequency_ise_hz2_s','max_frequency_error_hz','artifact')
    with (output/'cases.csv').open('w',newline='',encoding='utf-8-sig') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(table)
    (output/'cases.json').write_text(json.dumps(table,indent=2,allow_nan=False))
    return report


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--run',action='append',required=True,help='name=directory')
    p.add_argument('--reference',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--seed',type=int,default=7)
    a=p.parse_args();pairs=[item.split('=',1) for item in a.run]
    if any(len(item)!=2 or not item[0] for item in pairs) or len({item[0] for item in pairs})!=len(pairs):p.error('Unique name=directory runs required')
    result=compare_runs({name:Path(root) for name,root in pairs},a.output,a.reference,a.bootstrap,a.seed)
    print(json.dumps(dict(summaries=result['summaries'],paired_differences=result['paired_differences']),indent=2))

if __name__=='__main__':main()
