"""Independent full-coordinate Modelica/IDA reference for the two-agent33 map."""
from __future__ import annotations
import argparse,hashlib,json,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from .grid33 import Circuit33,Plant33,OMEGA,PHASES
from .controllers import FixedController
from .specs import ScenarioSpec
from .termination import terminate_trace, censor_contacts
from .metrics import Trace,score
from .provenance import save_provenance
from .native118 import gate
from .native_sampling import read_native_csv


def generate_reference(spec: ScenarioSpec,controller=FixedController()):
    if spec.map_id not in {'GRID33-K2','GRID33-K2-TIE'}:raise ValueError('Native33 needs the 33 two-VSG map')
    # Qualification and generated equations share the declared event contract.
    plant=Plant33(spec);c=plant.circuit
    literal=lambda x:format(float(x),'.17g')
    vector=lambda x:'{'+','.join(map(literal,x))+'}'
    params=np.stack([c.baseline_M,c.baseline_D],axis=-1)
    params[c.control_indices]=controller.parameters(params[c.control_indices],1)[0]
    fixed=c.e>0
    # Bus1 has no shunt/storage: its source current is the exact alias of
    # branch1 current. Fix only the independent branch current at initialization.
    fixed[3*c.gen_index[0]:3*c.gen_index[0]+3]=False
    fixed_vector='{'+','.join('true' if value else 'false' for value in fixed)+'}'
    lines=['within VSG33Bench;','model Network',
        f'  parameter Real M[3]={vector(params[:,0])};',f'  parameter Real D[3]={vector(params[:,1])};',
        f'  Real x[{c.nx}](start={vector(c.initial.imag)},fixed={fixed_vector});',
        f'  Real theta[3](start={vector(np.angle(c.emf))},each fixed=true);',
        '  Real deltaOmega[3](each start=0,each fixed=true);',
        '  output Real frequency[3];','  output Real power[3];','  Real u[9];',
        '  output Real voltage[33];','  output Real sourceCurrentRms[3];','  output Real sourceCurrentPeak[3];',
        '  output Real faultActive;',
        '  discrete Real firstSlip(start=-1,fixed=true);',
        '  Real operatingMaxDisplacement[3];','  Real operatingMinDisplacement[3];']
    fault=plant.faults[0] if plant.faults else None
    if fault:
        lines.extend(['''  model GroundFault
    parameter Real tOn;
    parameter Real tOff;
    parameter Real rPhase;
    parameter Real rGround;
    parameter Real rOpen;
    input Real v[3];
    output Real i[3];
    Boolean closed[3];
    discrete Real actualOpenTime[3](each start=-1,each fixed=true);
    discrete Boolean opened[3](each start=false,each fixed=true);
    discrete Integer signAtCommand[3](each start=0,each fixed=true);
    discrete Real nextCheckTime[3](each start=tOff,each fixed=true);
    Real g[3]; Real neutral; Real breakerCurrent[3];
  equation
    neutral=rGround*sum(g[p]*v[p] for p in 1:3)/(1+rGround*sum(g));
    for p in 1:3 loop
      closed[p]=time>=tOn and not opened[p];
      g[p]=1/rOpen+(if closed[p] then 1/rPhase else 0);
      breakerCurrent[p]=if closed[p] then (v[p]-neutral)/rPhase else 0;
      i[p]=g[p]*(v[p]-neutral);
      when time>=pre(nextCheckTime[p]) then
        signAtCommand[p]=if time>=tOff and pre(signAtCommand[p])==0 then (if pre(breakerCurrent[p])>=0 then 1 else -1) else pre(signAtCommand[p]);
        opened[p]=pre(opened[p]) or (time>=tOff and ((pre(signAtCommand[p])==0 and pre(breakerCurrent[p])==0) or (pre(signAtCommand[p])<>0 and pre(signAtCommand[p])*pre(breakerCurrent[p])<=0)));
        actualOpenTime[p]=if not pre(opened[p]) and opened[p] then time else pre(actualOpenTime[p]);
        nextCheckTime[p]=if opened[p] then Modelica.Constants.inf else time+0.0001;
      end when;
    end for;
  end GroundFault;''',
        f'  GroundFault fault(tOn={literal(fault.on_s)},tOff={literal(fault.off_s)},rPhase={literal(fault.phase_resistance_ohm)},rGround={literal(fault.ground_resistance_ohm)},rOpen={literal(c.open_r)});'])
    lines.append('equation')
    lines.append('  faultActive=if fault.closed[1] or fault.closed[2] or fault.closed[3] then 1 else 0;' if fault else '  faultActive=0;')
    for j in range(c.ng):
        trips=[e for e in plant.switch_events if e.kind=='source_trip' and e.target==c.gen_buses[j]+1]
        exited=' or '.join(f'time >= {literal(e.on_s)}' for e in trips) or 'false'
        displacement=f'theta[{j+1}]-({literal(np.angle(c.emf[j]))})'
        lines.extend([f'  operatingMaxDisplacement[{j+1}]=if {exited} then -Modelica.Constants.inf else {displacement};',
                      f'  operatingMinDisplacement[{j+1}]=if {exited} then Modelica.Constants.inf else {displacement};'])
        for p in range(3):lines.append(f'  u[{3*j+p+1}]={literal(abs(c.emf[j]))}*sin(theta[{j+1}]+({literal(PHASES[p])}));')
        terms='+'.join(f'x[{3*c.gen_buses[j]+p+1}]*x[{3*c.gen_index[j]+p+1}]' for p in range(3))
        lines.append(f'  power[{j+1}]={literal(2*c.base/3)}*({terms});')
        if j in c.external_indices:lines.append(f'  der(deltaOmega[{j+1}])=0;')
        else:
            commands=[e for e in plant.power_events if e.kind=='source_power' and e.target==c.gen_buses[j]+1]
            trips=[e for e in plant.switch_events if e.kind=='source_trip' and e.target==c.gen_buses[j]+1]
            setpoint=literal(c.pset_w[j])+''.join(f'+({literal(e.amplitude*1e6)})*{gate(e)}' for e in commands)
            m,d=f'M[{j+1}]',f'D[{j+1}]'
            if trips:
                condition=' or '.join(f'time >= {literal(e.on_s)}' for e in trips)
                setpoint=f'(if {condition} then 0 else {setpoint})'
                m=f'(if {condition} then {literal(c.baseline_M[j])} else {m})'
                d=f'(if {condition} then {literal(c.baseline_D[j])} else {d})'
            lines.append(f'  {m}*der(deltaOmega[{j+1}])=({setpoint}-power[{j+1}])/1e9-{d}*deltaOmega[{j+1}];')
        lines.extend([f'  der(theta[{j+1}])={literal(OMEGA)}+deltaOmega[{j+1}];',f'  frequency[{j+1}]=60+deltaOmega[{j+1}]/{literal(2*np.pi)};'])
    lines.append('  when max(operatingMaxDisplacement)-min(operatingMinDisplacement)>=2*Modelica.Constants.pi then firstSlip=if pre(firstSlip)<0 then time else pre(firstSlip); end when;')
    for node in range(c.nb):
        differences='+'.join(f'(x[{3*node+p+1}]-x[{3*node+(p+1)%3+1}])^2' for p in range(3))
        lines.append(f'  voltage[{node+1}]={literal(c.vref)}*sqrt((2.0/9.0)*({differences}));')
    current_scale=literal(np.sqrt(2/3)*c.base/c.vref)
    for j,index in enumerate(c.gen_index):
        phases=[f'x[{3*index+p+1}]' for p in range(3)]
        lines.append(f'  sourceCurrentRms[{j+1}]={current_scale}*sqrt(('+ '+'.join(f'{x}^2' for x in phases)+')/3);')
        lines.append(f'  sourceCurrentPeak[{j+1}]={current_scale}*max({{'+','.join(f'abs({x})' for x in phases)+'});')
    if fault:
        for p in range(3):lines.append(f'  fault.v[{p+1}]={literal(np.sqrt(2/3)*c.vref)}*x[{3*(fault.target-1)+p+1}];')
    k,b=c.k.tocsr(),c.b.tocsr()
    for row in range(c.nx):
        terms=[f'({literal(v)})*x[{col+1}]' for col,v in zip(k.indices[k.indptr[row]:k.indptr[row+1]],k.data[k.indptr[row]:k.indptr[row+1]])]
        terms.extend(f'({literal(v)})*u[{col+1}]' for col,v in zip(b.indices[b.indptr[row]:b.indptr[row+1]],b.data[b.indptr[row]:b.indptr[row+1]]))
        for e in spec.events:
            if e.kind=='load_z' and row//3==e.target-1:
                g=e.amplitude*1e6/c.base/abs(c.v0[e.target-1])**2
                terms.append(f'-({literal(g)})*{gate(e)}*x[{row+1}]')
            elif e.kind in {'line_trip','source_trip'}:
                if e.kind=='line_trip':
                    index=c.nb+e.target-1
                    closed=c.case.branch[e.target-1,2] if c.case.branch[e.target-1,10] else c.open_r/c.zref
                    delta=e.open_resistance_ohm/c.zref-closed
                else:
                    j=np.flatnonzero(c.gen_buses==e.target-1)[0];index=c.gen_index[j]
                    delta=(e.open_resistance_ohm-c.r_source)/c.zref
                if row//3==index:terms.append(f'-({literal(delta)})*{gate(e)}*x[{row+1}]')
        if fault and row//3==fault.target-1:terms.append(f'-fault.i[{row%3+1}]/{literal(np.sqrt(2/3)*c.base/c.vref)}')
        lines.append(f'  {literal(c.e[row])}*der(x[{row+1}])='+(' + '.join('('+term+')' for term in terms) if terms else '0')+';')
    lines.append('end Network;')
    return '\n'.join(lines)+'\n',c


def run_native(spec: ScenarioSpec,output: Path,controller=FixedController()):
    output=output.resolve();output.mkdir(parents=True,exist_ok=False)
    save_provenance(output,spec.digest)
    source,c=generate_reference(spec,controller)
    work=output/'build';work.mkdir();(work/'Network.mo').write_text(source)
    script=f'''loadModel(Modelica, {{"4.1.0"}});
loadString("package VSG33Bench end VSG33Bench;");
loadFile("Network.mo");
getErrorString();
buildModel(VSG33Bench.Network,stopTime={spec.task.end_s:.17g},numberOfIntervals={round(spec.task.end_s/spec.decision_s)},tolerance=1e-8,outputFormat="csv",variableFilter="time|frequency.*|theta.*|power.*|voltage.*|sourceCurrent.*|firstSlip|faultActive|fault.actualOpenTime.*");
getErrorString();'''
    (work/'build.mos').write_text(script)
    print(f'Compiling native33 in {work}',flush=True)
    build=subprocess.run(['omc','build.mos'],cwd=work,capture_output=True,text=True)
    (work/'build.log').write_text(build.stdout+build.stderr)
    binary=work/'VSG33Bench.Network'
    if build.returncode or not binary.exists():raise RuntimeError(f'Native33 build failed: {work/"build.log"}')
    path=output/'native.csv'
    print('Running native33 IDA/KLU reference',flush=True)
    simulation=subprocess.run([str(binary),f'-stopTime={spec.task.end_s:.17g}',f'-stepSize={spec.decision_s:.17g}',
        '-maxStepSize=0.0001','-s=ida','-idaLS=klu','-r='+str(path)],cwd=work,capture_output=True,text=True)
    (output/'native.log').write_text(simulation.stdout+simulation.stderr)
    if simulation.returncode or not path.exists():raise RuntimeError(f'Native33 simulation failed: {output/"native.log"}')
    data,alignment=read_native_csv(path,spec)
    return score_reference(spec,output,data,source,c,controller,alignment)


def score_reference(spec,output,data,source,c,controller,alignment):
    if abs(data['time'].iloc[-1]-spec.task.end_s)>1e-7:raise RuntimeError('Native33 did not reach requested horizon')
    t=np.linspace(0,spec.task.end_s,round(spec.task.end_s/spec.decision_s)+1)
    arrays={name:np.stack([np.interp(t,data['time'],data[f'{name}[{j+1}]']) for j in range(c.ng)],axis=-1) for name in ('frequency','theta','power')}
    active=np.ones_like(arrays['frequency'],bool)
    for e in spec.events:
        if e.kind=='source_trip':active[:,c.gen_buses==e.target-1]&=(t<e.on_s-1e-9)[:,None]
    for target,label,count in (('voltage','voltage',33),('source_current_rms_a','sourceCurrentRms',3),('source_current_peak_a','sourceCurrentPeak',3)):
        arrays[target]=np.stack([np.interp(t,data['time'],data[f'{label}[{j+1}]']) for j in range(count)],axis=-1)
    positions=np.clip(np.searchsorted(data['time'].to_numpy(),t+1e-10,side='right')-1,0,len(data)-1)
    arrays['fault_active']=data['faultActive'].to_numpy()[positions]>.5
    np.savez_compressed(output/'full_horizon_signals.npz',time=t,active_agents=active,control_source_indices=c.control_indices,**arrays)
    tr=Trace(t,arrays['frequency'],arrays['theta'],arrays['power'],voltage_v=arrays['voltage'],current_rms_a=arrays['source_current_rms_a'],active_agents=active,fault_active=arrays['fault_active'])
    fault=next((e for e in spec.events if e.kind=='three_phase_ground_fault'),None)
    opened=[float(data[f'fault.actualOpenTime[{p+1}]'].iloc[-1]) for p in range(3)] if fault else []
    slip=float(data['firstSlip'].iloc[-1])
    tr, termination=terminate_trace(tr,spec.task,slip if slip>=0 else None)
    count=len(tr.time)
    np.savez_compressed(output/'signals.npz',time=tr.time,active_agents=active[:count],control_source_indices=c.control_indices,**{k:v[:count] for k,v in arrays.items()})
    opened=censor_contacts(opened,float(tr.time[-1]))
    cleared=not fault or min(opened)>=0
    start=max(opened) if fault and cleared else fault.on_s if fault else min((e.on_s for e in spec.events),default=0.)
    before_event_failure=start>=tr.time[-1]
    if before_event_failure:start=float(tr.time[0])
    result=score(tr,spec.task,start_s=start,cleared=cleared,first_slip_s=termination['first_slip_s'])
    result.update(termination_report=termination,failed_before_metric_event=bool(before_event_failure))
    result.update(scenario_id=spec.scenario_id,scenario_sha256=spec.digest,native_open_s=opened,controller=vars(controller),
        model_sha256=hashlib.sha256(source.encode()).hexdigest(),backend='OpenModelica33_IDA_KLU_100us_maxstep',n_agents=2,n_monitored_sources=3,
        event_time_alignment=alignment,sampling='right_limit_event_groups_with_1e-8s_root_time_tolerance')
    (output/'scenario.json').write_text(json.dumps(spec.to_dict(),indent=2))
    (output/'map_manifest.json').write_text(json.dumps(c.manifest(),indent=2))
    (output/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    return result


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('scenario',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(run_native(ScenarioSpec.read(args.scenario),args.output),indent=2))

if __name__=='__main__':main()
