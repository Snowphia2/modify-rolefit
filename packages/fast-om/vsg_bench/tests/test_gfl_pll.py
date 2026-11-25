"""C++ PLL component invariants; coupled-grid numerical qualification is separate."""
from pathlib import Path
import subprocess


def test_cpp_pll_steady_rotation_limits_trip_and_antiwindup(tmp_path):
    root = Path(__file__).resolve().parents[2]
    source = tmp_path / 'pll_contract.cc'
    source.write_text(r'''
#include "vsg_bench/components/gfl_pll.h"
#include <cassert>
using namespace vsg_bench;
int main() {
  GFLPLLConfig c{100e6,22000.};
  const double pi=std::acos(-1.), voltage=std::sqrt(2./3)*c.voltage_base;
  const double p=70e6,q=10e6;
  for(double angle : {0.,.4,1.8,3.1}) {
    GFLState s{p,angle,0.,voltage,0.,(2./3)*p/voltage,-(2./3)*q/voltage};
    std::array<double,3> v{voltage*std::cos(angle),voltage*std::cos(angle-2*pi/3),voltage*std::cos(angle+2*pi/3)};
    auto out=GFLPLL(c,s,v,p,p,q,true);
    assert(std::abs(out.power-p)<1e-6 && std::abs(out.reactive-q)<1e-6);
    for(int index : {0,2,3,4,5,6}) assert(std::abs(out.derivative[index])<1e-5);
    assert(std::abs(out.derivative[1]-2*pi*60)<1e-12);
    assert(std::abs(out.current[0]+out.current[1]+out.current[2])<1e-10);
    auto offline=GFLPLL(c,s,v,p,p,q,false);
    for(double i:offline.current) assert(i==0.);
    assert(offline.derivative==out.derivative); // trip disconnects port; internal dynamics persist
    s[5]*=10;s[6]*=10;
    auto limited=GFLPLL(c,s,v,p,p,q,true);
    double ia=limited.current[0],ib=(limited.current[1]-limited.current[2])/std::sqrt(3.);
    assert(std::abs(std::hypot(ia,ib)-std::sqrt(2./3)*c.current_limit_pu*c.rated/c.voltage_base)<1e-9);
    s[3]=s[4]=0.;auto zero=GFLPLL(c,s,{0.,0.,0.},p,p,q,true);
    for(double value:zero.derivative) assert(std::isfinite(value));
    assert(zero.power==0 && zero.reactive==0);
  }
  GFLState s{p,0.,2*pi*c.max_deviation_hz,voltage,voltage,0.,0.};
  auto out=GFLPLL(c,s,{voltage,-voltage/2,-voltage/2},p,p,q,true);
  assert(out.derivative[2]==0.);
  assert(std::abs(out.derivative[1]-2*pi*70)<1e-12);
  s[4]=-voltage;out=GFLPLL(c,s,{voltage,-voltage/2,-voltage/2},p,p,q,true);
  assert(out.derivative[2]<0.); // integrator can move back into range
  s[0]=p;out=GFLPLL(c,s,{voltage,-voltage/2,-voltage/2},2*p,p/2,q,true);
  assert(out.derivative[0]==(p/2-p)/c.power_tau);
  c.floor_pu=2;bool rejected=false;
  try {GFLPLL(c,s,{0.,0.,0.},p,p,q,true);} catch(const std::invalid_argument&) {rejected=true;}
  assert(rejected);
}
''')
    binary = tmp_path / 'pll_contract'
    subprocess.run(['g++', '-std=c++17', '-O2', '-I', str(root), str(source), '-o', str(binary)], check=True, capture_output=True)
    subprocess.run([str(binary)], check=True, capture_output=True)
