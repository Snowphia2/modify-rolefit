#pragma once
#include "gfl_pll.h"
#include <complex>
#include <vector>

namespace vsg_bench {
// Electrical coordinates are per-unit rotating phasors, physical value = Im(x*carrier).
class GFLBank {
 public:
  struct Port {
    int bus;
    GFLPLLConfig config;
    GFLState initial;
  };
  struct Result {
    std::vector<GFLState> derivative;
    std::vector<std::complex<double>> force;
    std::vector<GFLPLLOutput> diagnostics;
  };
  GFLBank(std::vector<Port> ports, int buses, int coordinates, double base_w,
          double voltage_base) : ports_(std::move(ports)), buses_(buses), nx_(coordinates),
          base_(base_w), voltage_(voltage_base) {
    if (buses<1 || coordinates<3*buses || !std::isfinite(base_) || base_<=0 ||
        !std::isfinite(voltage_) || voltage_<=0)
      throw std::invalid_argument("Invalid GFL electrical bases or dimensions");
    std::vector<bool> seen(buses,false);
    for (const auto& port:ports_) {
      port.config.Validate();
      if (port.bus<0 || port.bus>=buses || seen[port.bus] || port.config.voltage_base!=voltage_ || port.config.frequency_hz!=60.)
        throw std::invalid_argument("Invalid/duplicate GFL port or voltage base");
      seen[port.bus]=true;
      for(double x:port.initial) if(!std::isfinite(x)) throw std::invalid_argument("Nonfinite initial GFL state");
    }
    Reset();
  }
  void Reset() { state_.clear(); for(const auto& p:ports_)state_.push_back(p.initial); }
  const std::vector<GFLState>& State() const { return state_; }
  std::vector<double> Snapshot() const {
    std::vector<double> out;
    for(const auto& s:state_)out.insert(out.end(),s.begin(),s.end());
    return out;
  }
  void Restore(const std::vector<double>& values) {
    if(values.size()!=7*ports_.size())throw std::invalid_argument("GFL snapshot dimensions differ");
    for(double x:values)if(!std::isfinite(x))throw std::invalid_argument("Nonfinite GFL snapshot");
    auto replacement=state_;
    for(size_t i=0;i<replacement.size();++i)
      std::copy_n(values.begin()+7*i,7,replacement[i].begin());
    state_=std::move(replacement);
  }
  Result Evaluate(const std::vector<std::complex<double>>& x,double time,
                  const std::vector<GFLState>& states,const std::vector<double>& pref,
                  const std::vector<double>& available,const std::vector<double>& q,
                  const std::vector<bool>& online) const {
    const size_t n=ports_.size();
    if(x.size()!=size_t(nx_) || states.size()!=n || pref.size()!=n || available.size()!=n ||
        q.size()!=n || online.size()!=n || !std::isfinite(time))
      throw std::invalid_argument("GFL input dimensions/time differ");
    const auto carrier=std::exp(std::complex<double>(0,2*std::acos(-1.)*60*time));
    const double vb=std::sqrt(2./3)*voltage_,ib=std::sqrt(2./3)*base_/voltage_;
    Result out;out.force.resize(nx_);
    for(size_t i=0;i<n;++i) {
      const auto& port=ports_[i];std::array<double,3> voltage;
      for(int phase=0;phase<3;++phase)voltage[phase]=vb*(x[3*port.bus+phase]*carrier).imag();
      auto result=GFLPLL(port.config,states[i],voltage,pref[i],available[i],q[i],online[i]);
      out.derivative.push_back(result.derivative);out.diagnostics.push_back(result);
      // GFL output is balanced positive sequence: reconstruct its analytic current.
      // This retains the quadrature component and avoids a spurious counter-rotating RHS.
      const double alpha=result.current[0];
      const double beta=(result.current[1]-result.current[2])/std::sqrt(3.);
      const auto positive=std::complex<double>(-beta,alpha)/ib/carrier;
      for(int phase=0;phase<3;++phase)
        out.force[3*port.bus+phase]+=positive*std::exp(std::complex<double>(0,-2*std::acos(-1.)*phase/3));
    }
    return out;
  }
 private:
  std::vector<Port> ports_;
  std::vector<GFLState> state_;
  int buses_,nx_;
  double base_,voltage_;
};
}  // namespace vsg_bench
