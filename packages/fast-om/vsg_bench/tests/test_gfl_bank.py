"""Units, coordinate conversion and transactional GFL state contract."""
from pathlib import Path
import subprocess


def test_rotating_gfl_norton_port_and_state_restore(tmp_path):
    root=Path(__file__).resolve().parents[2]
    source=tmp_path/'bank.cc'
    source.write_text(r'''
#include "vsg_bench/components/gfl_bank.h"
#include <cassert>
using namespace vsg_bench;
int main(){
  double pi=std::acos(-1.),vb=std::sqrt(2./3)*22000.,base=100e6;
  GFLPLLConfig c{100e6,22000.};
  GFLState initial{70e6,0.,0.,vb,0.,(2./3)*70e6/vb,-(2./3)*10e6/vb};
  GFLBank bank({{1,c,initial}},3,12,base,22000.);
  for(double time:{0.,.0123,.1}){
    double angle=2*pi*60*time;auto carrier=std::exp(std::complex<double>(0,angle));
    std::vector<std::complex<double>> x(12);
    for(int p=0;p<3;++p)x[3+p]=std::exp(std::complex<double>(0,pi/2-2*pi*p/3));
    auto states=bank.State();states[0][1]=angle;
    auto result=bank.Evaluate(x,time,states,{70e6},{100e6},{10e6},{true});
    // A balanced stationary operating point has a constant rotating RHS.
    assert(std::abs(result.force[3]-std::complex<double>(10e6/base,70e6/base))<1e-12);
    double power=0.;
    for(int p=0;p<3;++p){
      double v=vb*(x[3+p]*carrier).imag();
      double current=std::sqrt(2./3)*base/22000.*(result.force[3+p]*carrier).imag();
      assert(std::abs(current-result.diagnostics[0].current[p])<1e-9);power+=v*current;
    }
    assert(std::abs(power-70e6)<1e-6);
    for(int row:{0,1,2,6,7,8,9,10,11})assert(result.force[row]==std::complex<double>(0,0));
    auto offline=bank.Evaluate(x,time,states,{70e6},{100e6},{10e6},{false});
    for(auto force:offline.force)assert(force==std::complex<double>(0,0));
  }
  auto snapshot=bank.Snapshot();auto changed=snapshot;changed[1]=2.;bank.Restore(changed);
  assert(bank.State()[0][1]==2.);bank.Reset();assert(bank.Snapshot()==snapshot);
  changed.push_back(0);bool failed=false;
  try{bank.Restore(changed);}catch(const std::invalid_argument&){failed=true;}
  assert(failed && bank.Snapshot()==snapshot);
  auto invalid=snapshot;invalid[3]=std::numeric_limits<double>::infinity();failed=false;
  try{bank.Restore(invalid);}catch(const std::invalid_argument&){failed=true;}
  assert(failed && bank.Snapshot()==snapshot);
}
''')
    binary=tmp_path/'bank'
    subprocess.run(['g++','-std=c++17','-O2','-I',str(root),str(source),'-o',str(binary)],check=True,capture_output=True)
    subprocess.run([str(binary)],check=True,capture_output=True)
