"""Registered baseline clearance scans, immutable physical runtimes."""
from pathlib import Path
import json,os,sys,shutil,subprocess,concurrent.futures
ROOT=Path('/root/autodl-tmp/proj_elc/261008-100-vsg')
sys.path.insert(0,str(ROOT))
from vsg_bench.qualify import snapshot_runtime
from vsg_bench.experiment import source_hashes,digest,write_json
from vsg_bench.envpool_build import native_sources
from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec
OUT=ROOT/'outputs/vsg_bench/clearance_baseline_campaign_v1'
OUT.mkdir(exist_ok=False)
runtime=OUT/'runtime';snapshot_runtime(runtime,source_hashes())
(runtime/'envpool_openmodelica_lab').symlink_to((ROOT/'envpool_openmodelica_lab').resolve(),target_is_directory=True)
build=ROOT/'outputs/vsg_bench/envpool_build';m=json.loads((build/'build_manifest.json').read_text())
assert m['source_sha256']==native_sources() and digest(build/m['extension_file'])==m['extension_sha256']
b=runtime/'outputs/vsg_bench/envpool_build';b.mkdir(parents=True)
for name in ['build_manifest.json',m['extension_file']]:shutil.copy2(build/name,b/name)
top=ROOT/'openmodelica_vsg/data/extracted/topology.json';dest=runtime/top.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(top,dest)
grid=[0,.025,.05,.075,.1,.125,.15,.2,.3,.4,.6,.8,1.2]
jobs=[]
for map_id,bus,init in [('GRID39-A10',31,'periodic_original39'),('GRID118-A54',69,'map_default')]:
 s=ScenarioSpec('clearance_'+map_id,map_id,(EventSpec('fault','three_phase_ground_fault',bus,2.,2.1),),TaskSpec(mode='survival',end_s=45.,confirmation_s=2.),decision_s=.01,integration_s=.0001,initialization=init,provenance='clearance_baseline_campaign_v1')
 template=OUT/(map_id+'.json');write_json(template,s.to_dict())
 for method,extra in [('fixed_default',[]),('fixed_MD4',['--m-factor','4','--d-factor','4']),('adaptive_bench',['--adaptive-bench'])]:
  jobs.append(dict(name=map_id+'_'+method,cwd=str(runtime),template=str(template),extra=extra,scope='nonlearned_baseline'))
old=ROOT/'outputs/vsg_bench/33_tie_sync_method_frozen_v1';run=old/'run'
s=ScenarioSpec.from_dict(json.loads((run/'kang_ppo_adapted/seed_1/test/suite.json').read_text())['scenarios'][8])
from dataclasses import replace
s=replace(s,scenario_id='clearance_GRID33_K2_TIE',task=replace(s.task,mode='survival'))
template=OUT/'GRID33-K2-TIE.json'
raw=s.to_dict()
for event in raw['events']:event.pop('ramp_s',None)  # Original frozen schema predates wind ramps.
write_json(template,raw)
for method in ['kang_ppo_adapted','yang_sac_adapted','mappo_stab']:
 for seed in range(1,6):
  selection=json.loads((run/method/f'seed_{seed}/selection.json').read_text());checkpoint=Path(selection['selected']['checkpoint'])
  assert digest(checkpoint)==selection['selected']['checkpoint_sha256']
  jobs.append(dict(name=f'GRID33-K2-TIE_{method}_seed{seed}',cwd=str(old/'runtime'),template=str(template),extra=['--checkpoint',str(checkpoint)],checkpoint_sha256=digest(checkpoint),scope='validation_selected_trained_baseline'))
jobs.append(dict(name='GRID33-K2-TIE_fixed_default',cwd=str(old/'runtime'),template=str(template),extra=[],scope='nonlearned_baseline'))
write_json(OUT/'registration.json',dict(jobs=jobs,durations_s=grid,primary='survival_no_pole_slip_complete_horizon_actual_clear',horizon_s=45.,map39_118_fault_on_s=2.,map33_fault_on_s=10.,baseline_selection='existing_validation_selection_no_new_tuning',limits=['fast_backend_boundary_not_independent_native_CCT','MD4_is_declared_reference_not_validation_tuned','39_118_RL_checkpoints_not_formally_trained'],extension_sha256=m['extension_sha256'],runtime_source_sha256=source_hashes()))
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
def work(job):
 output=OUT/job['name'];cmd=[str(ROOT/'.venv-marl/bin/python'),'-m','vsg_bench.frontier',job['template'],'--durations',*[str(x) for x in grid],'--output',str(output),'--electrical-backend','envpool','--envpool-threads','1',*job['extra']]
 status=OUT/(job['name']+'.status.json')
 with (OUT/(job['name']+'.log')).open('w') as log:
  p=subprocess.Popen(cmd,cwd=job['cwd'],env=env,stdout=log,stderr=subprocess.STDOUT)
  write_json(status,dict(pid=p.pid,state='running',command=cmd));rc=p.wait()
 write_json(status,dict(pid=p.pid,state='completed',returncode=rc,frontier_exists=(output/'frontier.json').is_file()))
 return dict(name=job['name'],returncode=rc)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
 results=list(pool.map(work,jobs))
write_json(OUT/'campaign_status.json',dict(state='completed',jobs=results))
