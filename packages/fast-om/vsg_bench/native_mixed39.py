"""Independent full-coordinate Modelica reference for coupled SG/VSG39 prototype.

The reference includes loads, setpoints, finite switching and one sampled fault. Device
capacity, excitation and PSS remain separate, explicitly unverified map claims.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from .mixed39_plant import Mixed39Plant
from .specs import EventSpec
from .experiment import write_json,digest
from .provenance import save_provenance
from .grid33 import OMEGA,PHASES
from .controllers import FixedController


def model(plant,controller: FixedController=FixedController()):
    c=plant.circuit;cfg=c.sg_config
    literal=lambda value:format(float(value),'.17g')
    vector=lambda values:'{'+','.join(map(literal,values))+'}'
    def condition(event):
        return f'time>={literal(event.on_s)}'+(f' and time<{literal(event.off_s)}' if event.off_s is not None else '')
    fixed=c.e>0
    for j,node in enumerate(c.gen_buses):
        if c.e[3*node]==0 and c.load_g[node]==0:fixed[3*c.gen_index[j]:3*c.gen_index[j]+3]=False
    fixed_literal='{'+','.join('true' if value else 'false' for value in fixed)+'}'
    parameters=np.stack([c.baseline_M,c.baseline_D],axis=-1)
    parameters[c.control_indices]=controller.parameters(parameters[c.control_indices],1)[0]
    lines=['within Mixed39Bench;','model Network',
        f'  Real x[{c.nx}](start={vector(c.initial.imag)},fixed={fixed_literal});',
        f'  Real theta[{c.ng}](start={vector(np.angle(c.emf))},each fixed=true);',
        f'  Real deltaOmega[{c.ng}](each start=0,each fixed=true);',
        f'  Real mechanicalPower[{len(c.sg_indices)}](start={vector(c.pset_w[c.sg_indices])},each fixed=true);' if len(c.sg_indices) else '',
        f'  Real power[{c.ng}];',f'  Real frequency[{c.ng}];',f'  Real u[{3*c.ng}];',
        f'  Real voltage[{c.nb}];',f'  Real sourceCurrentRms[{c.ng}];',f'  Real sourceCurrentPeak[{c.ng}];',
        '  Real faultActive;',f'  Real operatingMaxDisplacement[{c.ng}];',f'  Real operatingMinDisplacement[{c.ng}];',
        '  discrete Real firstSlip(start=-1,fixed=true);']
    fault=plant.faults[0] if plant.faults else None
    if fault:
        from .modelica_ground_fault import GROUND_FAULT_DEFINITION
        lines.extend([GROUND_FAULT_DEFINITION,
            f'  GroundFault fault(tOn={literal(fault.on_s)},tOff={literal(fault.off_s)},rPhase={literal(fault.phase_resistance_ohm)},rGround={literal(fault.ground_resistance_ohm)},rOpen={literal(c.open_r)});'])
    lines.append('equation')
    lines.append('  faultActive=if fault.closed[1] or fault.closed[2] or fault.closed[3] then 1 else 0;' if fault else '  faultActive=0;')
    for j in range(c.ng):
        setpoint=literal(c.pset_w[j])
        for event in plant.spec.events:
            if event.kind=='source_power' and event.target-1==c.gen_buses[j]:
                setpoint+=f'+(if {condition(event)} then {literal(event.amplitude*1e6)} else 0)'
        trips=[event for event in plant.switch_events if event.kind=='source_trip' and event.target-1==c.gen_buses[j]]
        if trips:
            exited=' or '.join(condition(event) for event in trips)
            setpoint=f'(if {exited} then 0 else ({setpoint}))'
        else:exited='false'
        displacement=f'theta[{j+1}]-({literal(np.angle(c.emf[j]))})'
        lines.extend([f'  operatingMaxDisplacement[{j+1}]=if {exited} then -Modelica.Constants.inf else {displacement};',
            f'  operatingMinDisplacement[{j+1}]=if {exited} then Modelica.Constants.inf else {displacement};'])
        for phase in range(3):lines.append(f'  u[{3*j+phase+1}]={literal(abs(c.emf[j]))}*sin(theta[{j+1}]+({literal(PHASES[phase])}));')
        product='+'.join(f'x[{3*c.gen_buses[j]+phase+1}]*x[{3*c.gen_index[j]+phase+1}]' for phase in range(3))
        lines.append(f'  power[{j+1}]={literal(2*c.base/3)}*({product});')
        if j in c.sg_indices:
            lines.append(f'  {literal(cfg.governor_tau_s)}*der(mechanicalPower[{j+1}])=min({literal(cfg.maximum_power_w)},max({literal(cfg.minimum_power_w)},({setpoint})-{literal(cfg.governor_w_per_rad_s)}*deltaOmega[{j+1}]))-mechanicalPower[{j+1}];')
            input_power=f'mechanicalPower[{j+1}]'
        else:input_power=f'({setpoint})'
        m,d=literal(parameters[j,0]),literal(parameters[j,1])
        if trips:m=f'(if {exited} then {literal(c.baseline_M[j])} else {m})';d=f'(if {exited} then {literal(c.baseline_D[j])} else {d})'
        acceleration=f'  {m}*der(deltaOmega[{j+1}])=({input_power}-power[{j+1}])/1e9-{d}*deltaOmega[{j+1}];'
        if j in c.external_indices:acceleration=f'  der(deltaOmega[{j+1}])=0;'
        lines.extend([acceleration,
            f'  der(theta[{j+1}])={literal(OMEGA)}+deltaOmega[{j+1}];',
            f'  frequency[{j+1}]=60+deltaOmega[{j+1}]/(2*Modelica.Constants.pi);'])
    lines.append('  when max(operatingMaxDisplacement)-min(operatingMinDisplacement)>=2*Modelica.Constants.pi then firstSlip=if pre(firstSlip)<0 then time else pre(firstSlip); end when;')
    for node in range(c.nb):
        differences='+'.join(f'(x[{3*node+phase+1}]-x[{3*node+(phase+1)%3+1}])^2' for phase in range(3))
        lines.append(f'  voltage[{node+1}]={literal(c.vref)}*sqrt((2.0/9.0)*({differences}));')
    scale=literal(np.sqrt(2/3)*c.base/c.vref)
    for j,index in enumerate(c.gen_index):
        phases=[f'x[{3*index+phase+1}]' for phase in range(3)]
        lines.append(f'  sourceCurrentRms[{j+1}]={scale}*sqrt(('+ '+'.join(f'{x}^2' for x in phases)+')/3);')
        lines.append(f'  sourceCurrentPeak[{j+1}]={scale}*max({{'+','.join(f'abs({x})' for x in phases)+'});')
    if fault:
        for phase in range(3):lines.append(f'  fault.v[{phase+1}]={literal(np.sqrt(2/3)*c.vref)}*x[{3*(fault.target-1)+phase+1}];')
    k,b=c.k.tocsr(),c.b.tocsr()
    for row in range(c.nx):
        terms=[f'({literal(value)})*x[{col+1}]' for col,value in zip(k.indices[k.indptr[row]:k.indptr[row+1]],k.data[k.indptr[row]:k.indptr[row+1]])]
        terms.extend(f'({literal(value)})*u[{col+1}]' for col,value in zip(b.indices[b.indptr[row]:b.indptr[row+1]],b.data[b.indptr[row]:b.indptr[row+1]]))
        for event in plant.spec.events:
            if event.kind=='load_z' and row//3==event.target-1:
                conductance=event.amplitude*1e6/c.base/abs(c.v0[event.target-1])**2
                terms.append(f'-({literal(conductance)})*(if {condition(event)} then 1 else 0)*x[{row+1}]')
            elif event.kind in {'line_trip','source_trip'}:
                if event.kind=='line_trip':
                    index=c.nb+event.target-1
                    closed=c.case.branch[event.target-1,2] if c.case.branch[event.target-1,10] else c.open_r/c.zref
                    delta=event.open_resistance_ohm/c.zref-closed
                else:
                    source_index=np.flatnonzero(c.gen_buses==event.target-1)[0];index=c.gen_index[source_index]
                    delta=(event.open_resistance_ohm-c.r_source)/c.zref
                if row//3==index:terms.append(f'-({literal(delta)})*(if {condition(event)} then 1 else 0)*x[{row+1}]')
        if fault and row//3==fault.target-1:terms.append(f'-fault.i[{row%3+1}]/{scale}')
        lines.append(f'  {literal(c.e[row])}*der(x[{row+1}])='+(' + '.join('('+term+')' for term in terms) if terms else '0')+';')
    lines.append('end Network;');return '\n'.join(lines)+'\n'


def run(output: Path,end_s: float=.3,load_mw: float=100.,event_s: float=.05,events=None,initialization: str='unconstrained_declared',
        controller: FixedController=FixedController(),python_reference: bool=True,map_id: str='GRID39-K5',load_bus: int | None=None):
    if end_s<=0 or abs(end_s/.01-round(end_s/.01))>1e-8 or not np.isfinite(end_s) or (events is None and
        (end_s<=event_s or event_s<0 or not np.isfinite([event_s,load_mw]).all())):
        raise ValueError('Mixed native probe needs finite load and complete decision grid')
    default_bus=5 if map_id=='GRID9-G4' else 2
    events=tuple(events) if events is not None else ((EventSpec('load','load_z',default_bus if load_bus is None else load_bus,event_s,amplitude=load_mw),) if load_mw else ())
    if len({event.event_id for event in events})!=len(events) or any(event.on_s>=end_s or (event.off_s is not None and event.off_s>end_s) for event in events):
        raise ValueError('Native mixed reference events must have unique identities and lie within its horizon')
    plant=Mixed39Plant(events,initialization=initialization,map_id=map_id);source=model(plant,controller);output=output.resolve();output.mkdir(parents=True,exist_ok=False)
    save_provenance(output,plant.circuit.case.source_sha256)
    work=output/'build';work.mkdir();(work/'Network.mo').write_text(source)
    write_json(output/'registration.json',dict(map_id=map_id,map=plant.circuit.metadata(),events=[vars(e) for e in events],horizon_s=end_s,
        integration_s=plant.h,decision_s=plant.dt,controller=vars(controller),model_sha256=digest(work/'Network.mo'),scope='unqualified_coupled_mixed_map_reference'))
    (work/'build.mos').write_text(f'''loadModel(Modelica, {{"4.1.0"}});
loadString("package Mixed39Bench end Mixed39Bench;");loadFile("Network.mo");
getErrorString();
buildModel(Mixed39Bench.Network,stopTime={end_s:.17g},numberOfIntervals={round(end_s/.01)},tolerance=1e-9,outputFormat="csv",variableFilter="time|frequency.*|theta.*|power.*|mechanicalPower.*|voltage.*|sourceCurrent.*|faultActive|fault.actualOpenTime.*|firstSlip");
getErrorString();''')
    try:
        built=subprocess.run(['omc','build.mos'],cwd=work,capture_output=True,text=True)
        (work/'build.log').write_text(built.stdout+built.stderr);binary=work/'Mixed39Bench.Network'
        if built.returncode or not binary.exists():raise RuntimeError('Independent mixed SG/VSG network build failed')
        executed=subprocess.run([str(binary),'-s=ida','-idaLS=klu','-maxStepSize=0.0001',
            f'-stopTime={end_s:.17g}','-stepSize=0.01','-r='+str(output/'native.csv')],cwd=work,capture_output=True,text=True)
        (output/'native.log').write_text(executed.stdout+executed.stderr)
        if executed.returncode:raise RuntimeError('Independent mixed SG/VSG network integration failed')
        from .native_sampling import read_native_csv
        from types import SimpleNamespace
        raw,event_alignment=read_native_csv(output/'native.csv',SimpleNamespace(events=events))
        times=np.arange(round(end_s/.01)+1)*.01
        if abs(raw['time'].iloc[-1]-end_s)>1e-7:raise ValueError('Native mixed network did not reach its registered horizon')
        native={key:(np.stack([np.interp(times,raw['time'],raw[f'{label}[{j+1}]']) for j in range(count)],axis=-1)
            if count else np.empty((len(times),0)))
            for key,label,count in [('frequency','frequency',plant.circuit.ng),('theta','theta',plant.circuit.ng),('power','power',plant.circuit.ng),
                ('sg_mechanical_power_w','mechanicalPower',len(plant.circuit.sg_indices)),('voltage','voltage',plant.circuit.nb),
                ('source_current_rms_a','sourceCurrentRms',plant.circuit.ng),('source_current_peak_a','sourceCurrentPeak',plant.circuit.ng)]}
        positions=np.clip(np.searchsorted(raw['time'].to_numpy(),times+1e-10,side='right')-1,0,len(raw)-1)
        native['fault_active']=raw['faultActive'].to_numpy()[positions]>.5
        native['active_agents']=np.ones_like(native['frequency'],bool)
        for event in events:
            if event.kind=='source_trip':native['active_agents'][:,plant.circuit.gen_buses==event.target-1]&=(times<event.on_s-1e-9)[:,None]
        contacts=[float(raw[f'fault.actualOpenTime[{phase+1}]'].iloc[-1]) for phase in range(3)] if plant.faults else None
        first_slip=float(raw['firstSlip'].iloc[-1])
        np.savez_compressed(output/'native.npz',time=times,**native)
        if not python_reference:
            report=dict(status='native_reference_only_unpaired',actual_open_s=contacts,native_first_slip_s=first_slip,
                event_time_alignment=event_alignment,
                exclusions=['precision_gate_passed','physical_SG_capacity_verified','all_electrical_gates_passed'])
            write_json(output/'report.json',report);return report
        c=plant.circuit;parameters=np.stack([c.baseline_M[c.control_indices],c.baseline_D[c.control_indices]],axis=-1)[None]
        parameters=controller.parameters(parameters[0],1)
        history=[plant.reset()]
        for _ in times[1:]:history.append(plant.step(parameters))
        python={key:np.concatenate([row[key] for row in history]) for key in native}
        np.savez_compressed(output/'native.npz',time=times,**native);np.savez_compressed(output/'python.npz',time=times,**python)
        errors=dict(frequency_hz=float(abs(native['frequency']-python['frequency']).max()),
            relative_angle_deg=float(abs((native['theta']-native['theta'][:,:1])-(python['theta']-python['theta'][:,:1])).max()*180/np.pi),
            power_w=float(abs(native['power']-python['power']).max()),mechanical_power_w=float(abs(native['sg_mechanical_power_w']-python['sg_mechanical_power_w']).max(initial=0)))
        errors.update(voltage_v=float(abs(native['voltage']-python['voltage']).max()),
            source_current_rms_a=float(abs(native['source_current_rms_a']-python['source_current_rms_a']).max()),
            source_current_peak_a=float(abs(native['source_current_peak_a']-python['source_current_peak_a']).max()))
        if contacts is not None:errors['contact_s']=float(abs(plant.actual_open[0]-np.asarray(contacts)).max())
        report=dict(passed_frequency_angle_gate=errors['frequency_hz']<.001 and errors['relative_angle_deg']<.1,
            errors=errors,sg_mechanical_change_w=float(abs(python['sg_mechanical_power_w'][-1]-c.pset_w[c.sg_indices]).max(initial=0)),
            status='coupled_prototype_trace_comparison',actual_open_s=contacts,native_first_slip_s=first_slip,
            event_time_alignment=event_alignment,
            operating_masks_equal=bool(np.array_equal(native['active_agents'],python['active_agents'])),
            exclusions=['physical_SG_capacity_verified','EnvPool_integrated','long_horizon_gate_passed','all_electrical_gates_passed'])
        write_json(output/'report.json',report);return report
    except BaseException as error:
        write_json(output/'invalid.json',dict(type=type(error).__name__,error=str(error)));raise


def run_native(spec,output: Path,controller: FixedController=FixedController()):
    """Standard benchmark reference artifacts with native substep slip detection."""
    from .metrics import Trace,score
    from .termination import terminate_trace,censor_contacts
    if (spec.map_id not in {'GRID39-K5','GRID9-G4'} and not spec.map_id.startswith('WEAKGRID')) or spec.decision_s!=.01:
        raise ValueError('Mixed native reference requires its explicit map/initialization and10ms decisions')
    if not spec.map_id.startswith('WEAKGRID') and spec.initialization!='declared_limits_prepared':
        raise ValueError('Mixed native reference needs prepared initial point')
    report=run(output,end_s=spec.task.end_s,events=spec.events,initialization=spec.initialization,
        controller=controller,python_reference=False,map_id=spec.map_id)
    return score_reference(spec,output,controller,report)


def score_reference(spec,output: Path,controller: FixedController,report: dict):
    """Score independently measured native arrays; never execute fast physics."""
    from .metrics import Trace,score
    from .termination import terminate_trace,censor_contacts
    with np.load(output/'native.npz') as data:arrays={key:data[key].copy() for key in data.files}
    time=arrays.pop('time');c=Mixed39Plant(initialization=spec.initialization,map_id=spec.map_id).circuit
    trace=Trace(time,arrays['frequency'],arrays['theta'],arrays['power'],arrays['voltage'],arrays['source_current_rms_a'],arrays['fault_active'],arrays['active_agents'])
    native_slip=report['native_first_slip_s']
    trace,termination=terminate_trace(trace,spec.task,native_slip if native_slip>=0 else None)
    count=len(trace.time)
    np.savez_compressed(output/'full_horizon_signals.npz',time=time,control_source_indices=c.control_indices,**arrays)
    np.savez_compressed(output/'signals.npz',time=trace.time,control_source_indices=c.control_indices,**{key:value[:count] for key,value in arrays.items()})
    opened=censor_contacts(report['actual_open_s'] or [],float(trace.time[-1]))
    fault=next((e for e in spec.events if e.kind=='three_phase_ground_fault'),None)
    cleared=not fault or min(opened)>=0
    start=max(opened) if fault and cleared else fault.on_s if fault else min((e.on_s for e in spec.events),default=0.)
    before=start>=trace.time[-1]
    if before:start=float(trace.time[0])
    result=score(trace,spec.task,start_s=start,cleared=cleared,first_slip_s=termination['first_slip_s'])
    result.update(scenario_id=spec.scenario_id,scenario_sha256=spec.digest,controller=vars(controller),
        backend=f'OpenModelica_{spec.map_id}_IDA_KLU_100us_maxstep',n_agents=len(c.control_indices),n_monitored_sources=c.ng,
        native_open_s=opened,termination_report=termination,failed_before_metric_event=bool(before))
    result.update(event_time_alignment=report['event_time_alignment'],sampling='right_limit_event_groups_with_1e-8s_root_time_tolerance')
    write_json(output/'scenario.json',spec.to_dict());write_json(output/'map_manifest.json',c.metadata())
    write_json(output/'result.json',result);return result


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--end-s',type=float,default=.3);parser.add_argument('--load-mw',type=float,default=100.)
    parser.add_argument('--event-s',type=float,default=.05)
    parser.add_argument('--events',type=Path,help='JSON array of explicit EventSpec objects; replaces the default load')
    parser.add_argument('--initialization',default='unconstrained_declared',help='Mixed: declared_limits_prepared; weak: scrVALUE_xrVALUE')
    parser.add_argument('--map-id',choices=('GRID39-K5','GRID9-G4','WEAKGRID-Y2','WEAKGRID-Y4','WEAKGRID-Y8'),default='GRID39-K5')
    parser.add_argument('--load-bus',type=int,help='Default2 for mixed39 and5 for mixed9')
    args=vars(parser.parse_args())
    if args['events'] is not None:args['events']=tuple(EventSpec(**event) for event in json.loads(args['events'].read_text()))
    print(json.dumps(run(**args),indent=2))


if __name__=='__main__':main()
