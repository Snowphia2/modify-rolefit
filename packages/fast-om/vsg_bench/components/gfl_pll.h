#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace vsg_bench {
// State: filtered P, PLL angle/integrator, filtered vd/vq, current id/iq.
using GFLState = std::array<double, 7>;
struct GFLPLLConfig {
  double rated, voltage_base, current_limit_pu = 1.2, floor_pu = .1;
  double power_tau = .1, bandwidth_hz = 10., damping = .707;
  double voltage_tau = .005, current_tau = .002;
  double frequency_hz = 60., max_deviation_hz = 10.;
  void Validate() const {
    for (double value : {rated, voltage_base, current_limit_pu, floor_pu,
                        power_tau, bandwidth_hz, damping, voltage_tau,
                        current_tau, frequency_hz, max_deviation_hz})
      if (!std::isfinite(value) || value <= 0)
        throw std::invalid_argument("GFL PLL parameters must be finite positive");
    if (floor_pu > 1) throw std::invalid_argument("GFL PLL voltage floor exceeds nominal");
  }
};
struct GFLPLLOutput {
  GFLState derivative;
  std::array<double, 3> current;
  double power, reactive;
};
inline GFLPLLOutput GFLPLL(const GFLPLLConfig& c, const GFLState& s,
                          const std::array<double, 3>& v, double pref,
                          double available, double q, bool online) {
  c.Validate();
  for (double value : s) if (!std::isfinite(value)) throw std::invalid_argument("Nonfinite GFL state");
  for (double value : v) if (!std::isfinite(value)) throw std::invalid_argument("Nonfinite GFL voltage");
  for (double value : {pref, available, q}) if (!std::isfinite(value)) throw std::invalid_argument("Nonfinite GFL command");
  const double pi = std::acos(-1.);
  const double va = (2*v[0]-v[1]-v[2])/3, vb = (v[1]-v[2])/std::sqrt(3.);
  const double cosine = std::cos(s[1]), sine = std::sin(s[1]);
  const double magnitude = std::hypot(s[3], s[4]);
  const double floor = std::sqrt(2./3)*c.voltage_base*c.floor_pu;
  const double error = std::clamp(s[4]/std::max(magnitude, floor), -1., 1.);
  const double wn = 2*pi*c.bandwidth_hz, maximum = 2*pi*c.max_deviation_hz;
  const double deviation = std::clamp(s[2]+2*c.damping*wn*error, -maximum, maximum);
  const double requested_p = std::min(std::max(s[0], 0.), std::max(available, 0.));
  const double requested_s = std::hypot(requested_p, q);
  const double capacity = requested_s > c.rated ? c.rated/requested_s : 1.;
  const double denominator = std::max(magnitude*magnitude, floor*floor);
  const double requested_d = (2./3)*capacity*requested_p*magnitude/denominator;
  const double requested_q = -(2./3)*capacity*q*magnitude/denominator;
  const double limit = std::sqrt(2./3)*c.current_limit_pu*c.rated/c.voltage_base;
  const double requested_i = std::hypot(requested_d, requested_q);
  const double command_scale = requested_i > limit ? limit/requested_i : 1.;
  GFLPLLOutput out;
  out.derivative = {
      (std::min(c.rated,std::min(std::max(pref,0.),std::max(available,0.)))-s[0])/c.power_tau,
      2*pi*c.frequency_hz+deviation,
      ((s[2]>=maximum && error>0) || (s[2]<=-maximum && error<0)) ? 0. : wn*wn*error,
      (va*cosine+vb*sine-s[3])/c.voltage_tau,
      (-va*sine+vb*cosine-s[4])/c.voltage_tau,
      (command_scale*requested_d-s[5])/c.current_tau,
      (command_scale*requested_q-s[6])/c.current_tau};
  const double actual_i = std::hypot(s[5],s[6]);
  const double scale = !online ? 0. : actual_i>limit ? limit/actual_i : 1.;
  const double ia = scale*(s[5]*cosine-s[6]*sine);
  const double ib = scale*(s[5]*sine+s[6]*cosine);
  out.current = {ia,-ia/2+std::sqrt(3.)*ib/2,-ia/2-std::sqrt(3.)*ib/2};
  out.power = v[0]*out.current[0]+v[1]*out.current[1]+v[2]*out.current[2];
  out.reactive = 1.5*(vb*ia-va*ib);
  return out;
}
}  // namespace vsg_bench
