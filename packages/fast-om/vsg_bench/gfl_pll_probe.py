"""Independent Modelica/C++ PLL trajectory comparison, before grid coupling."""
from __future__ import annotations
import argparse
from pathlib import Path
import subprocess
from types import SimpleNamespace
import numpy as np
from .experiment import digest, write_json
from .gfl_modelica import GFL_PLL_MODEL
from .native_sampling import read_native_csv
from .provenance import save_provenance


def run(output: Path) -> dict:
    output=output.resolve();output.mkdir(parents=True,exist_ok=False)
    save_provenance(output,'GFL_PLL_component_not_coupled_grid')
    root=Path(__file__).resolve().parents[1]
    header=root/'vsg_bench/components/gfl_pll.h'
    (output/'gfl_pll.h').write_bytes(header.read_bytes())
    source='model PLLProbe\n'+GFL_PLL_MODEL+'''
  WindCurrent wind(rated=100000000,voltageBase=22000,startP=80000000,
    startAngle=0,startVoltage=sqrt(2.0/3.0)*22000,startQ=40000000);
  Real ratio; Real q; Real available; Real pref; Real angle;
equation
  ratio=if time>=0.05 and time<0.12 then 0.05 else if time>=0.12 and time<0.13 then 0 else 1;
  pref=if time>=0.1 and time<0.2 then 40000000 else 80000000;
  available=if time>=0.15 and time<0.25 then 30000000 else 100000000;
  q=if time>=0.03 and time<0.08 then 120000000 else 40000000;
  angle=120*Modelica.Constants.pi*time+(if time>=0.18 then 0.15 else 0);
  wind.v={sqrt(2.0/3.0)*22000*ratio*cos(angle),
    sqrt(2.0/3.0)*22000*ratio*cos(angle-2*Modelica.Constants.pi/3),
    sqrt(2.0/3.0)*22000*ratio*cos(angle+2*Modelica.Constants.pi/3)};
  wind.pref=pref;wind.available=available;wind.q=q;
  wind.online=not (time>=0.3 and time<0.35);
end PLLProbe;
'''
    (output/'PLLProbe.mo').write_text(source)
    (output/'build.mos').write_text('loadModel(Modelica,{"4.1.0"});loadFile("PLLProbe.mo");\nbuildModel(PLLProbe,stopTime=0.4,numberOfIntervals=400,tolerance=1e-10,outputFormat="csv",variableFilter="time|wind.*");getErrorString();')
    build=subprocess.run(['omc','build.mos'],cwd=output,capture_output=True,text=True)
    (output/'build.log').write_text(build.stdout+build.stderr)
    if build.returncode or not (output/'PLLProbe').exists() or 'Error:' in build.stdout+build.stderr:raise RuntimeError('PLL Modelica build failed')
    native=subprocess.run([str(output/'PLLProbe'),'-s=ida','-maxStepSize=.00001','-r='+str(output/'native.csv')],cwd=output,capture_output=True,text=True)
    (output/'native.log').write_text(native.stdout+native.stderr)
    if native.returncode:raise RuntimeError('PLL Modelica simulation failed')
    # RK4 component integration only; coupled SparsePlant still requires its own gate.
    runner=r'''
#include "gfl_pll.h"
#include <fstream>
#include <iomanip>
using namespace vsg_bench;
GFLPLLOutput evaluate(double t,const GFLState& s) {
  GFLPLLConfig c{100e6,22000.};double pi=std::acos(-1.);
  double ratio=t>=.05&&t<.12?.05:t>=.12&&t<.13?0.:1.;
  double angle=120*pi*t+(t>=.18?.15:0.);
  double v=std::sqrt(2./3)*22000*ratio;
  return GFLPLL(c,s,{v*std::cos(angle),v*std::cos(angle-2*pi/3),v*std::cos(angle+2*pi/3)},
    t>=.1&&t<.2?40e6:80e6,t>=.15&&t<.25?30e6:100e6,t>=.03&&t<.08?120e6:40e6,!(t>=.3&&t<.35));
}
int main(){
  double voltage=std::sqrt(2./3)*22000.;
  GFLState s{80e6,0.,0.,voltage,0.,(2./3)*80e6/voltage,-(2./3)*40e6/voltage};
  std::ofstream file("cpp.csv");file<<std::setprecision(17);
  file<<"time,pstate,angle,integrator,vd,vq,id,iq,current1,current2,current3,power,reactive\n";
  const double h=.00001;
  for(int tick=0;tick<=40000;++tick){
    double t=tick*h;
    if(tick%100==0){auto out=evaluate(t,s);file<<t;for(double a:s)file<<","<<a;for(double a:out.current)file<<","<<a;file<<","<<out.power<<","<<out.reactive<<"\n";}
    if(tick==40000)break;
    auto k1=evaluate(t,s).derivative;GFLState a=s;
    for(int j=0;j<7;++j)a[j]=s[j]+h*k1[j]/2;
    auto k2=evaluate(t+h/2,a).derivative;
    for(int j=0;j<7;++j)a[j]=s[j]+h*k2[j]/2;
    auto k3=evaluate(t+h/2,a).derivative;
    for(int j=0;j<7;++j)a[j]=s[j]+h*k3[j];
    // Event endpoints use the left input for integration, right input for output.
    auto k4=evaluate((tick+1)*h-1e-12,a).derivative;
    for(int j=0;j<7;++j)s[j]+=h*(k1[j]+2*k2[j]+2*k3[j]+k4[j])/6;
  }
}
'''
    (output/'runner.cc').write_text(runner)
    compiled=subprocess.run(['g++','-std=c++17','-O2','runner.cc','-o','runner'],cwd=output,capture_output=True,text=True)
    (output/'cpp_build.log').write_text(compiled.stdout+compiled.stderr)
    compiled.check_returncode();subprocess.run([str(output/'runner')],cwd=output,check=True)
    events=tuple(SimpleNamespace(on_s=t,off_s=None) for t in (.03,.05,.08,.1,.12,.13,.15,.18,.2,.25,.3,.35))
    raw,alignment=read_native_csv(output/'native.csv',SimpleNamespace(events=events))
    cpp=np.genfromtxt(output/'cpp.csv',delimiter=',',names=True)
    labels=['pstate','angle','integrator','vd','vq','id','iq','current[1]','current[2]','current[3]','power','reactive']
    times=cpp['time'];columns=list(cpp.dtype.names)[1:]
    if abs(raw['time'].iloc[-1]-.4)>1e-8:raise ValueError('PLL native horizon incomplete')
    reference=np.stack([np.interp(times,raw['time'],raw['wind.'+name]) for name in labels],axis=-1)
    candidate=np.stack([cpp[name] for name in columns],axis=-1)
    if len(times)!=401 or not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError('PLL component trajectories incomplete or nonfinite')
    errors=abs(reference-candidate).max(axis=0)
    gates=np.array([10.,1e-4,.01,.1,.1,.1,.1,.1,.1,.1,5000.,5000.])
    np.savez_compressed(output/'signals.npz',time=times,cpp=candidate,native=reference,labels=labels)
    report=dict(passed=bool(np.all(errors<=gates)),max_errors=dict(zip(labels,errors.tolist())),gates=dict(zip(labels,gates.tolist())),
        horizon_s=.4,cpp_integration_s=1e-5,native_solver='IDA',native_max_step_s=1e-5,
        event_alignment=alignment,source_sha256={name:digest(output/name) for name in ('gfl_pll.h','runner.cc','runner','PLLProbe.mo','PLLProbe','native.csv','cpp.csv')},
        scope='independent_PLL_component_dynamic_trajectory',envpool_integration_complete=False,coupled_grid_qualification=False)
    write_json(output/'report.json',report);return report


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    import json
    result=run(p.parse_args().output);print(json.dumps(result,indent=2))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
