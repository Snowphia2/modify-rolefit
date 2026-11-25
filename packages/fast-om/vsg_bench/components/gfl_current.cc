#include <algorithm>
#include <cmath>
#include <cstdint>

// Physical ampere outputs use outward injection into the network. This kernel
// is a component preparation; it is not yet an EnvPool network RHS.
extern "C" void gfl_current(int n, const double* v, const double* state,
 const double* q, const double* available, const std::uint8_t* online,
 double rated, double vll, double current_pu, double floor_pu, double* result) {
 const double rt3=std::sqrt(3.0), floor=std::sqrt(2.0/3.0)*vll*floor_pu;
 const double imax=std::sqrt(2.0/3.0)*current_pu*rated/vll;
 for (int j=0;j<n;++j) {
  const double* volts=v+3*j; double* out=result+8*j;
  double a=(2.0*volts[0]-volts[1]-volts[2])/3.0;
  double b=(volts[1]-volts[2])/rt3, magnitude=std::hypot(a,b);
  double p=std::min(std::max(0.0,state[j]),std::max(0.0,available[j]));
  double reactive=q[j], s=std::hypot(p,reactive);
  bool capacity=s>rated;
  if (capacity) {p*=rated/s; reactive*=rated/s;}
  double denominator=std::max(magnitude*magnitude,floor*floor);
  double ia=(2.0/3.0)*(p*a+reactive*b)/denominator;
  double ib=(2.0/3.0)*(p*b-reactive*a)/denominator;
  double amplitude=std::hypot(ia,ib); bool limited=amplitude>imax;
  if (limited) {ia*=imax/amplitude; ib*=imax/amplitude;}
  if (!online[j]) {ia=0.0;ib=0.0;}
  out[0]=ia;out[1]=-.5*ia+.5*rt3*ib;out[2]=-.5*ia-.5*rt3*ib;
  out[3]=volts[0]*out[0]+volts[1]*out[1]+volts[2]*out[2];
  out[4]=1.5*(b*ia-a*ib);
  out[5]=capacity;out[6]=limited;out[7]=magnitude<floor;
 }
}

extern "C" void gfl_power_step(int n,const double* state,const double* reference,
 const double* available,double rated,double tau,double dt,double* next) {
 const double weight=-std::expm1(-dt/tau);
 for (int j=0;j<n;++j) {
  const double target=std::min(rated,std::min(std::max(0.0,reference[j]),std::max(0.0,available[j])));
  next[j]=state[j]+weight*(target-state[j]);
 }
}
