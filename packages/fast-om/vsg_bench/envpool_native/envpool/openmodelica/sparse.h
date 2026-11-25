#include "../../../components/gfl_bank.h"
#pragma once
#include "envpool/openmodelica/data.h"
#include <cmath>
#include <slu_zdefs.h>
namespace om {
struct Sparse {
  int rows, cols;
  std::vector<int> ptr, idx;
  CVec val;
  Sparse(const Data &d, const std::string &pre) {
    auto &shape = d.get(pre + "shape");
    rows = shape[0];
    cols = shape[1];
    auto &a = d.arrays.at(pre + "data");
    if (a.shape.size() == 2)
      val = complex_vector(a.v);
    else {
      for (double v : a.v)
        val.emplace_back(v, 0);
    }
    for (double v : d.get(pre + "indices"))
      idx.push_back(v);
    for (double v : d.get(pre + "indptr"))
      ptr.push_back(v);
  }
  CVec Multiply(const CVec &x) const {
    CVec y(rows);
    for (int c = 0; c < cols; ++c)
      for (int j = ptr[c]; j < ptr[c + 1]; ++j)
        y[idx[j]] += val[j] * x[c];
    return y;
  }
};
class Solver {
  SuperMatrix l{}, u{};
  std::vector<int> pc, pr;
  int n;

public:
  Solver(const Sparse &k, const Vec &e, double step, bool raw_matrix=false)
      : pc(k.cols), pr(k.cols), n(k.cols) {
    std::vector<int> ptr(n + 1), idx;
    std::vector<doublecomplex> vals;
    constexpr double gamma = 0.29289321881345254;
    for (int c = 0; c < n; ++c) {
      ptr[c] = idx.size();
      bool diagonal = false;
      for (int j = k.ptr[c]; j < k.ptr[c + 1]; ++j) {
        int r = k.idx[j];
        auto z = raw_matrix ? k.val[j] : -gamma * step * k.val[j];
        if (r == c) {
          if(!raw_matrix) z += e[c];
          diagonal = true;
        }
        idx.push_back(r);
        vals.push_back({z.real(), z.imag()});
      }
      if (!diagonal) {
        idx.push_back(c);
        vals.push_back({raw_matrix ? 0. : e[c], 0});
      }
    }
    ptr[n] = idx.size();
    SuperMatrix a, b;
    std::vector<doublecomplex> rhs(n);
    zCreate_CompCol_Matrix(&a, n, n, idx.size(), vals.data(), idx.data(),
                           ptr.data(), SLU_NC, SLU_Z, SLU_GE);
    zCreate_Dense_Matrix(&b, n, 1, rhs.data(), n, SLU_DN, SLU_Z, SLU_GE);
    superlu_options_t options;
    set_default_options(&options);
    options.ColPerm = COLAMD;
    SuperLUStat_t stat;
    StatInit(&stat);
    int info;
    zgssv(&options, &a, pc.data(), pr.data(), &l, &u, &b, &stat, &info);
    StatFree(&stat);
    Destroy_SuperMatrix_Store(&a);
    Destroy_SuperMatrix_Store(&b);
    if (info)
      throw std::runtime_error("SuperLU 矩阵分解失败: " + std::to_string(info));
  }
  Solver(const Solver &) = delete;
  ~Solver() {
    Destroy_SuperNode_Matrix(&l);
    Destroy_CompCol_Matrix(&u);
  }
  CVec Solve(const CVec &v) {
    std::vector<doublecomplex> rhs(n);
    for (int i = 0; i < n; ++i)
      rhs[i] = {v[i].real(), v[i].imag()};
    SuperMatrix b;
    zCreate_Dense_Matrix(&b, n, 1, rhs.data(), n, SLU_DN, SLU_Z, SLU_GE);
    SuperLUStat_t stat;
    StatInit(&stat);
    int info;
    zgstrs(NOTRANS, &l, &u, pc.data(), pr.data(), &b, &stat, &info);
    StatFree(&stat);
    Destroy_SuperMatrix_Store(&b);
    if (info)
      throw std::runtime_error("SuperLU 求解失败");
    CVec out(n);
    for (int i = 0; i < n; ++i)
      out[i] = {rhs[i].r, rhs[i].i};
    return out;
  }
};
class SparsePlant : public Plant {
  CVec x, emf;
  std::unique_ptr<vsg_bench::GFLBank> wind;
  Vec wind_pref, wind_available, wind_q, wind_exit, wind_power_schedule, wind_command_boundaries;
  size_t WindSize() const {return wind ? wind->State().size()*7 : 0;}
  vsg_bench::GFLBank::Result Wind(const CVec& voltage,double t,
                                const std::vector<vsg_bench::GFLState>& states) const {
    std::vector<bool> online(wind_exit.size());
    const double event_time=std::round(t*1e12)/1e12;
    for(size_t i=0;i<online.size();++i)online[i]=wind_exit[i]<0 || event_time<wind_exit[i];
    Vec pref=wind_pref;
    for(size_t row=0;row<wind_power_schedule.size();row+=5) {
      int slot=int(wind_power_schedule[row]);
      double on=wind_power_schedule[row+1],off=wind_power_schedule[row+2];
      double delta=wind_power_schedule[row+3],ramp=wind_power_schedule[row+4];
      if(event_time>=on && (off<0 || event_time<off))
        pref[slot]+=delta*(ramp>0?std::clamp((t-on)/ramp,0.,1.):1.);
    }
    return wind->Evaluate(voltage,t,states,pref,wind_available,wind_q,online);
  }
  Vec e, sign, stage_times, operating, stage_actual, switch_refinement_times;
  int event_stage = 0;
  bool fault_started = false;
  double base_w=1e8,vref=22000.,zref=4.84,phase_r=.001,ground_r=.01,open_r=1e6;
  std::vector<bool> fixed_frequency;
  std::vector<int> sg_indices,sg_slot;
  Vec mechanical_power;
  double governor_tau=.4,governor_gain=0.,mechanical_min=0.,mechanical_max=0.;
  double Governor(double pm,double speed,int source)const {
    double target=std::clamp(pset[source]-governor_gain*speed,mechanical_min,mechanical_max);
    return (target-pm)/governor_tau;
  }
  struct Projection {
    std::unique_ptr<Solver> solver;
    std::unique_ptr<Sparse> ii,bi;
    CVec vi,derivative;
    std::vector<int> bare;
    std::vector<int> algebraic,stored;
  };
  std::map<int,std::unique_ptr<Projection>> projections;
  void Project() {
    if((kind!=33 && kind!=34)) return;
    if(kind==34) {
      if(data->arrays.count("switch_refinement_times"))switch_refinement_times=data->get("switch_refinement_times");
      if(!std::is_sorted(switch_refinement_times.begin(),switch_refinement_times.end()) ||
         std::any_of(switch_refinement_times.begin(),switch_refinement_times.end(),[](double value){return !std::isfinite(value)||value<0.;}))
        throw std::runtime_error("Invalid mixed switching refinement schedule");
      int key=MatrixKey();
      if(!projections.count(key)) {
        std::string prefix="k"+std::to_string(key)+"_";
        auto p=std::make_unique<Projection>();Sparse a(*data,prefix+"project_a_");
        p->solver=std::make_unique<Solver>(a,Vec(),0.,true);
        p->ii=std::make_unique<Sparse>(*data,prefix+"project_stored_k_");
        p->bi=std::make_unique<Sparse>(*data,prefix+"project_stored_b_");
        p->vi=complex_vector(data->get(prefix+"coupling"));
        p->derivative=complex_vector(data->get(prefix+"derivative"));
        for(double row:data->get(prefix+"bare"))p->bare.push_back(int(row));
        for(double row:data->get(prefix+"algebraic"))p->algebraic.push_back(int(row));
        for(double row:data->get(prefix+"stored"))p->stored.push_back(int(row));
        projections[key]=std::move(p);
      }
      auto& p=*projections.at(key);int n=p.algebraic.size(),nc=p.stored.size();
      CVec stored(nc),rhs(n);for(int i=0;i<nc;++i)stored[i]=x[p.stored[i]];
      for(int r=0;r<n;++r)for(int c=0;c<nc;++c)rhs[r]-=p.vi[r*nc+c]*stored[c];
      auto forces=p.ii->Multiply(stored),input=p.bi->Multiply(Source(theta,time));
      for(int i=0;i<nc;++i)forces[i]+=input[i];
      if(wind) {
        auto injection=Wind(x,time,wind->State()).force;
        for(int i=0;i<nc;++i)forces[i]+=injection[p.stored[i]];
        for(int row:p.algebraic)if(std::abs(injection[row])>0)throw std::runtime_error("GFL port needs positive voltage storage");
      }
      for(size_t r=0;r<p.bare.size();++r){rhs[p.bare[r]]=0.;for(int c=0;c<nc;++c)rhs[p.bare[r]]-=p.derivative[r*nc+c]*forces[c];}
      auto values=p.solver->Solve(rhs);for(int i=0;i<n;++i)x[p.algebraic[i]]=values[i];return;
    }
    int key=MatrixKey(), n=3*nb, nc=nx-n;
    if(!projections.count(key)) {
      std::string prefix="k"+std::to_string(key)+"_";
      auto p=std::make_unique<Projection>();
      Sparse a(*data,prefix+"project_a_");
      p->solver=std::make_unique<Solver>(a,Vec(),0.,true);
      p->ii=std::make_unique<Sparse>(*data,prefix+"project_ii_");
      p->bi=std::make_unique<Sparse>(*data,prefix+"project_bi_");
      p->vi=complex_vector(data->get(prefix+"project_vi"));
      p->derivative=complex_vector(data->get(prefix+"project_derivative"));
      for(double row:data->get(prefix+"project_bare")) p->bare.push_back(int(row));
      projections[key]=std::move(p);
    }
    auto& p=*projections.at(key);
    auto source=Source(theta,time);
    CVec current(x.begin()+n,x.end()),rhs(n);
    for(int r=0;r<n;++r) for(int c=0;c<nc;++c) rhs[r]-=p.vi[r*nc+c]*current[c];
    auto forces=p.ii->Multiply(current), input=p.bi->Multiply(source);
    for(int i=0;i<nc;++i) forces[i]+=input[i];
    for(size_t r=0;r<p.bare.size();++r) {
      rhs[p.bare[r]]=0.;
      for(int c=0;c<nc;++c) rhs[p.bare[r]]-=p.derivative[r*nc+c]*forces[c];
    }
    auto voltage=p.solver->Solve(rhs);
    std::copy(voltage.begin(),voltage.end(),x.begin());
  }
  std::vector<int> masks, buses, gen_buses, gen_index;
  std::map<int, std::unique_ptr<Sparse>> ks;
  Sparse b;
  std::map<std::pair<int, long long>, std::unique_ptr<Solver>> solvers;
  std::map<std::pair<int,long long>,double> solver_steps;
  static constexpr double gamma = 0.29289321881345254;
  int Key() {
    int key = 0, f = 1;
    for (int m : masks) {
      key += m * f;
      f *= 8;
    }
    return key;
  }
  int MatrixKey() { return event_stage * 8 + Key(); }
  const Sparse &K() {
    int key = MatrixKey();
    if (!ks.count(key))
      ks[key] =
          std::make_unique<Sparse>(*data, "k" + std::to_string(key) + "_");
    return *ks[key];
  }
  Vec Physical(const CVec &v, double t) {
    Vec out(nx);
    auto carrier = std::exp(std::complex<double>(0, omega * t));
    for (int i = 0; i < nx; ++i)
      out[i] = (v[i] * carrier).imag();
    return out;
  }
  Vec Power(const CVec &v, double t) {
    auto real = Physical(v, t);
    Vec out(ng);
    for (int i = 0; i < ng; ++i)
      for (int p = 0; p < 3; ++p)
        out[i] += (2. / 3) * base_w * real[3 * gen_buses[i] + p] *
                  real[3 * gen_index[i] + p];
    return out;
  }
  CVec Source(const Vec &angle, double t) {
    CVec out(3 * ng);
    for (int i = 0; i < ng; ++i)
      for (int p = 0; p < 3; ++p)
        out[3 * i + p] =
            std::abs(emf[i]) *
            std::exp(std::complex<double>(0, angle[i] - omega * t +
                                                 (p == 0   ? 0
                                                  : p == 1 ? -2 * pi / 3
                                                           : 2 * pi / 3)));
    return out;
  }
  void ElectricalEvents() {
    if((kind!=33 && kind!=34)) Slip();
    int next = 0;
    for(size_t i=0; i<stage_times.size(); ++i)
      if(time >= stage_times[i]-1e-9) next = int(i)+1;
    if(next == event_stage) return;
    for(int i=event_stage; i<next; ++i) stage_actual[i] = time;
    event_stage = next;
    pset = data->get("stage"+std::to_string(next)+"_pset");
    operating = data->get("stage"+std::to_string(next)+"_operating");
    if(std::none_of(operating.begin(),operating.end(),[](double x){return x!=0.;}))
      throw std::runtime_error("No operating sources remain");
  }
  void Events() {
    int prior=MatrixKey();
    ElectricalEvents();
    FaultEvents();
    if((kind==33 || kind==34) && MatrixKey()!=prior) Project();
  }
  void FaultEvents() {
    long long tick = std::llrint(time * 10000),
              on = std::llrint(fault_on * 10000),
              opening = on + std::llrint(duration * 10000);
    if(duration>0 && ((kind==33 || kind==34) ? (!fault_started && time>=fault_on-1e-9) : tick==on)) {
      std::fill(masks.begin(),masks.end(),7);
      fault_started=true;
    }
    if (!(duration > 0 && tick >= opening && Key() != 0 &&
          std::abs(time * 10000 - tick) < 1e-5))
      return;
    auto real = Physical(x, time);
    for (size_t j = 0; j < masks.size(); ++j) {
      double g[3], sum = 0, denom = 1;
      int original = masks[j];
      for (int p = 0; p < 3; ++p) {
        g[p] = zref * (1/open_r + ((original & (1 << p)) ? 1/phase_r : 0));
        sum += real[3 * (buses[j] - 1) + p] * g[p];
        denom += (ground_r / zref) * g[p];
      }
      double neutral = (ground_r / zref) * sum / denom;
      for (int p = 0; p < 3; ++p) {
        int col = 3 * j + p;
        double current = real[3 * (buses[j] - 1) + p] - neutral,
               prior = sign[col];
        bool closed = original & (1 << p);
        if (closed && prior == 0)
          sign[col] = current >= 0 ? 1 : -1;
        if (closed && ((prior == 0 && current == 0) ||
                       (prior != 0 && prior * current <= 0))) {
          masks[j] &= ~(1 << p);
          actual_open[col] = time;
        }
      }
    }
  }
  void Substep(double step, const Vec &input_m, const Vec &input_d) {
    Vec m=input_m, d=input_d;
    for(int i:sg_indices)if(m[i]!=baseline_m[i] || d[i]!=baseline_d[i])throw std::runtime_error("SG rows cannot receive VSG control actions");
    if(kind==34)for(int i=0;i<ng;++i)if(fixed_frequency[i] && (m[i]!=baseline_m[i] || d[i]!=baseline_d[i]))
      throw std::runtime_error("Fixed external grid cannot receive VSG control actions");
    for(int i=0;i<ng;++i) if(operating[i]==0.) {m[i]=baseline_m[i];d[i]=baseline_d[i];}
    const auto &k = K();
    auto key = std::make_pair(MatrixKey(), std::llround(step * ((kind==33 || kind==34) ? 1e12 : 1e10)));
    if (!solvers.count(key)) {
      solvers[key] = std::make_unique<Solver>(k, e, step);
      solver_steps[key]=step;
    }
    auto &solver = *solvers[key];
    auto p = Power(x, time);
    Vec accel(ng), angle_end(ng), angle_stage(ng);
    Vec rate(mechanical_power.size()),pm_pred(mechanical_power.size());
    for (int i = 0; i < ng; ++i) {
      int slot=sg_slot[i];double input=slot<0?pset[i]:mechanical_power[slot];
      accel[i] = fixed_frequency[i] ? 0. : ((input - p[i]) / 1e9 - d[i] * w[i]) / m[i];
      if(slot>=0){rate[slot]=Governor(mechanical_power[slot],w[i],i);pm_pred[slot]=mechanical_power[slot]+step*rate[slot];}
      angle_end[i] =
          theta[i] + step * (omega + w[i]) + .5 * step * step * accel[i];
      angle_stage[i] = theta[i] + gamma * step * (omega + w[i]) +
                       .5 * (gamma * step) * (gamma * step) * accel[i];
    }
    auto fs = b.Multiply(Source(angle_stage, time + gamma * step)),
         fe = b.Multiply(Source(angle_end, time + step));
    std::vector<vsg_bench::GFLState> wind_start,wind_pred,wind_stage;
    vsg_bench::GFLBank::Result wind_initial;
    if(wind) {
      wind_start=wind->State();wind_initial=Wind(x,time,wind_start);
      wind_pred=wind_stage=wind_start;
      for(size_t i=0;i<wind_start.size();++i)for(int j=0;j<7;++j) {
        wind_pred[i][j]+=step*wind_initial.derivative[i][j];
        wind_stage[i][j]+=gamma*step*wind_initial.derivative[i][j];
      }
      auto injection=Wind(x,time+gamma*step,wind_stage).force;
      for(int i=0;i<nx;++i)fs[i]+=injection[i];
    }
    CVec ez(nx), rhs(nx);
    for (int i = 0; i < nx; ++i) {
      ez[i] = e[i] * x[i];
      rhs[i] = ez[i] + gamma * step * fs[i];
    }
    auto stage = solver.Solve(rhs);
    if(wind) {
      // Correct the implicit electrical stage using its own measured voltage.
      auto source=b.Multiply(Source(angle_stage,time+gamma*step));
      for(int iteration=0;iteration<2;++iteration) {
        auto injection=Wind(stage,time+gamma*step,wind_stage).force;
        for(int i=0;i<nx;++i){fs[i]=source[i]+injection[i];rhs[i]=ez[i]+gamma*step*fs[i];}
        stage=solver.Solve(rhs);
      }
      CVec predicted(nx);for(int i=0;i<nx;++i)predicted[i]=x[i]+(stage[i]-x[i])/gamma;
      auto injection=Wind(predicted,time+step-1e-12,wind_pred).force;
      for(int i=0;i<nx;++i)fe[i]+=injection[i];
    }
    auto ks=k.Multiply(stage);
    for (int i = 0; i < nx; ++i)
      rhs[i] =
          ez[i] + step * (1 - gamma) * (ks[i] + fs[i]) + gamma * step * fe[i];
    auto end = solver.Solve(rhs);
    auto pe = Power(end, time + step);
    for (int i = 0; i < ng; ++i) {
      double ae =
          fixed_frequency[i] ? 0. : (((sg_slot[i]<0?pset[i]:pm_pred[sg_slot[i]]) - pe[i]) / 1e9 - d[i] * (w[i] + step * accel[i])) / m[i];
      if(sg_slot[i]>=0){int slot=sg_slot[i];mechanical_power[slot]+=.5*step*(rate[slot]+Governor(pm_pred[slot],w[i]+step*accel[i],i));}
      double we = w[i] + .5 * step * (accel[i] + ae);
      theta[i] += step * (omega + .5 * (w[i] + we));
      w[i] = we;
    }
    if(wind) {
      auto finish=Wind(end,time+step-1e-12,wind_pred);
      Vec updated;
      for(size_t i=0;i<wind_start.size();++i)for(int j=0;j<7;++j)
        updated.push_back(wind_start[i][j]+.5*step*(wind_initial.derivative[i][j]+finish.derivative[i][j]));
      wind->Restore(updated);
    }
    x = std::move(end);
    time += step;
    if((kind==33 || kind==34)) Events();
    Slip();
  }

public:
  SparsePlant(std::shared_ptr<const Data> d, double h, double dt, double on,
              double dur, double frac)
      : Plant(d, h, dt, on, dur, frac), b(*d, "b_") {
    e = data->get("e");
    fixed_frequency=std::vector<bool>(ng,false);
    sg_slot=std::vector<int>(ng,-1);
    if(kind==34) {
      governor_tau=data->scalar("governor_tau_s");governor_gain=data->scalar("governor_gain_w_per_rad_s");
      mechanical_min=data->scalar("mechanical_power_min_w");mechanical_max=data->scalar("mechanical_power_max_w");
      if(!(governor_tau>0 && governor_gain>0 && mechanical_min>=0 && mechanical_max>mechanical_min))throw std::runtime_error("Invalid SG governor contract");
      for(double row:data->get("sg_indices")) {
        int index=int(row);if(row!=index || index<0 || index>=ng || sg_slot[index]>=0)throw std::runtime_error("Invalid SG source role index");
        sg_slot[index]=sg_indices.size();sg_indices.push_back(index);
      }
      mechanical_power=data->get("initial_mechanical_power");
      if(mechanical_power.size()!=sg_indices.size())throw std::runtime_error("SG mechanical state count differs");
      for(double value:mechanical_power)if(!std::isfinite(value)||value<mechanical_min||value>mechanical_max)throw std::runtime_error("Initial SG mechanical state exceeds limits");
      std::vector<bool> assigned(ng,false);for(int index:sg_indices)assigned[index]=true;
      for(double row:data->get("external_indices")) {
        int index=int(row);if(row!=index||index<0||index>=ng||assigned[index])throw std::runtime_error("External grid source role overlaps or duplicates");
        assigned[index]=true;
      }
      for(double row:data->get("control_indices")) {
        int index=int(row);if(row!=index||index<0||index>=ng||assigned[index])throw std::runtime_error("Mixed SG/VSG source roles overlap or duplicate");
        assigned[index]=true;
      }
      if(std::any_of(assigned.begin(),assigned.end(),[](bool value){return !value;}))throw std::runtime_error("Mixed source has no declared SG or VSG role");
    }
    if((kind==33 || kind==34)) {
      base_w=data->scalar("base_w");vref=data->scalar("vref");zref=data->scalar("zref");
      phase_r=data->scalar("phase_resistance");ground_r=data->scalar("ground_resistance");
      open_r=data->scalar("contact_open_resistance");
      for(double index:data->get("external_indices")) fixed_frequency.at(int(index))=true;
    }
    stage_times = data->get("stage_times");
    emf = complex_vector(data->get("emf"));
    for (double v : data->get("fault_buses"))
      buses.push_back(v);
    for (double v : data->get("gen_buses"))
      gen_buses.push_back(v);
    for (double v : data->get("gen_index"))
      gen_index.push_back(v);
    if(data->has("wind_buses")) {
      if(kind!=34)throw std::runtime_error("Wind requires mixed SG/VSG circuit");
      const auto& nodes=data->get("wind_buses");const auto& initial=data->get("wind_initial");
      const auto& ratings=data->get("wind_rated_va");
      wind_pref=data->get("wind_pref_w");wind_available=data->get("wind_available_w");
      wind_q=data->get("wind_q_var");wind_exit=data->get("wind_exit_s");
      if(data->has("wind_power_schedule"))wind_power_schedule=data->get("wind_power_schedule");
      if(initial.size()!=7*nodes.size() || ratings.size()!=nodes.size() || wind_pref.size()!=nodes.size() ||
         wind_available.size()!=nodes.size() || wind_q.size()!=nodes.size() || wind_exit.size()!=nodes.size())
        throw std::runtime_error("Wind export dimensions differ");
      if(wind_power_schedule.size()%5)throw std::runtime_error("Invalid wind schedule shape");
      Vec last_end(nodes.size(),-2.);
      for(size_t row=0;row<wind_power_schedule.size();row+=5) {
        for(int col=0;col<5;++col)if(!std::isfinite(wind_power_schedule[row+col]))throw std::runtime_error("Nonfinite wind schedule");
        double slot=wind_power_schedule[row],on=wind_power_schedule[row+1],off=wind_power_schedule[row+2];
        double delta=wind_power_schedule[row+3],ramp=wind_power_schedule[row+4];
        if(slot!=std::floor(slot) || slot<0 || slot>=nodes.size() || on<=0 || ramp<0 ||
           (off!=-1. && off<=on+ramp))throw std::runtime_error("Invalid wind schedule event");
        int i=int(slot);
        if(wind_pref[i]+delta<0 || wind_pref[i]+delta>wind_available[i] || last_end[i]==-1. || last_end[i]>on)
          throw std::runtime_error("Wind command outside availability or overlapping events");
        last_end[i]=off;wind_command_boundaries.push_back(on);
        if(off>=0)wind_command_boundaries.push_back(off);
        if(ramp>0)wind_command_boundaries.push_back(on+ramp);
      }
      std::vector<vsg_bench::GFLBank::Port> ports;
      for(size_t i=0;i<nodes.size();++i) {
        if(nodes[i]!=std::floor(nodes[i]) || nodes[i]<0 || nodes[i]>=nb)throw std::runtime_error("Invalid wind bus");
        for(int phase=0;phase<3;++phase)if(e[3*int(nodes[i])+phase]<=0)throw std::runtime_error("Wind bus needs terminal capacitance");
        vsg_bench::GFLState state;std::copy_n(initial.begin()+7*i,7,state.begin());
        ports.push_back({int(nodes[i]),{ratings[i],vref},state});
        for(double value:{wind_pref[i],wind_available[i],wind_q[i],wind_exit[i]})
          if(!std::isfinite(value))throw std::runtime_error("Nonfinite wind command");
      }
      wind=std::make_unique<vsg_bench::GFLBank>(ports,nb,nx,base_w,vref);
    }
    Reset();
  }
  Vec Snapshot() const {
    Vec out{wind?5.:(kind==34?4.:1.),double(nx),double(ng),double(buses.size()),double(stage_times.size()),
      double(solver_steps.size()),time,max_slip,first_slip,double(event_stage),double(fault_started)};
    for(auto value:x) {out.push_back(value.real());out.push_back(value.imag());}
    for(const auto* values:{&theta,&w,&ref_theta}) out.insert(out.end(),values->begin(),values->end());
    for(int value:masks) out.push_back(value);
    for(const auto* values:{&sign,&actual_open,&stage_actual}) out.insert(out.end(),values->begin(),values->end());
    for(auto& entry:solver_steps) {out.push_back(entry.first.first);out.push_back(entry.first.second);out.push_back(entry.second);}
    out.insert(out.end(),mechanical_power.begin(),mechanical_power.end());
    if(wind){auto values=wind->Snapshot();out.insert(out.end(),values.begin(),values.end());}
    return out;
  }
  void ValidateSnapshot(const Vec& v) const {
    auto integer=[](double value){return std::isfinite(value) && value==std::floor(value);};
    if(v.size()<11 || !std::all_of(v.begin(),v.end(),[](double x){return std::isfinite(x);}) ||
      v[0]!=(wind?5.:(kind==34?4.:1.)) || v[1]!=nx || v[2]!=ng || v[3]!=buses.size() || v[4]!=stage_times.size() ||
      !integer(v[5]) || v[5]<0 || v[5]>100000)
      throw std::runtime_error("Snapshot schema or dimensions differ");
    size_t count=size_t(v[5]),head=11+2*nx+3*ng;
    if(v.size()!=head+7*buses.size()+stage_times.size()+3*count+mechanical_power.size()+WindSize())
      throw std::runtime_error("Snapshot length differs");
    double t=v[6],maximum=v[7],slip=v[8],stage=v[9];
    if(t<0 || maximum<0 || (slip<0 && slip!=-1) || slip>t+1e-9 ||
       (slip>=0 && maximum<2*pi) || !integer(stage) || stage<0 || stage>stage_times.size() ||
       (v[10]!=0 && v[10]!=1)) throw std::runtime_error("Snapshot physical counters invalid");
    int expected=0;
    for(double instant:stage_times) if(t>=instant-1e-9) ++expected;
    if(stage!=expected && !(kind==2 && t==0 && stage==0))
      throw std::runtime_error("Snapshot event stage differs from time");
    auto operating_saved=data->get("stage"+std::to_string(int(stage))+"_operating");
    if(std::none_of(operating_saved.begin(),operating_saved.end(),[](double x){return x!=0;}))
      throw std::runtime_error("Snapshot has no operating sources");
    for(int i=0;i<ng;++i) {
      if(v[11+2*nx+2*ng+i]!=std::arg(emf[i])) throw std::runtime_error("Snapshot initial angle reference differs");
      if(fixed_frequency[i] && v[11+2*nx+ng+i]!=0) throw std::runtime_error("External source frequency changed");
    }
    for(size_t i=0;i<buses.size();++i) {
      double mask=v[head+i];
      if(!integer(mask) || mask<0 || mask>7) throw std::runtime_error("Snapshot phase mask invalid");
      for(int p=0;p<3;++p) {
        size_t col=3*i+p;
        double direction=v[head+buses.size()+col],opened=v[head+4*buses.size()+col];
        if((direction!=-1 && direction!=0 && direction!=1) || (opened<0 && opened!=-1) || opened>t+1e-9 ||
           ((int(mask)&(1<<p)) && opened!=-1) || (!v[10] && (mask!=0 || opened!=-1)))
          throw std::runtime_error("Snapshot contact state invalid");
        if(opened>=0 && opened<fault_on+duration-1e-9) throw std::runtime_error("Snapshot contact opened before command");
      }
    }
    size_t offset=head+7*buses.size();
    for(size_t i=0;i<stage_times.size();++i) {
      double actual=v[offset+i];
      if(i<size_t(stage) ? (std::abs(actual-stage_times[i])>1e-9 || actual>t+1e-9) : actual!=-1)
        throw std::runtime_error("Snapshot actual event history differs");
    }
    offset+=stage_times.size();
    std::map<std::pair<int,long long>,double> seen;
    for(size_t i=0;i<count;++i) {
      double matrix=v[offset+3*i],key=v[offset+3*i+1],step=v[offset+3*i+2];
      double scale=(kind==33 || kind==34) ? 1e12 : 1e10;
      if(!integer(matrix) || matrix<0 || matrix>=8*(stage_times.size()+1) || !integer(key) ||
         step<=0 || step>.001+1e-12 || std::llround(step*scale)!=key ||
         !seen.emplace(std::make_pair(int(matrix),std::llround(key)),step).second)
        throw std::runtime_error("Snapshot solver cache contract invalid");
    }
    for(size_t i=v.size()-WindSize()-mechanical_power.size();i<v.size()-WindSize();++i)if(v[i]<mechanical_min || v[i]>mechanical_max)throw std::runtime_error("Snapshot SG mechanical power exceeds limits");
  }
  void Restore(const Vec& v) {
    ValidateSnapshot(v);
    // Build all derived factors before replacing mutable physical state.
    std::map<std::pair<int,long long>,std::unique_ptr<Solver>> rebuilt;
    std::map<std::pair<int,long long>,double> steps;
    size_t offset=11+2*nx+3*ng+7*buses.size()+stage_times.size();
    for(size_t i=0;i<size_t(v[5]);++i) {
      int matrix=int(v[offset+3*i]);long long key=std::llround(v[offset+3*i+1]);double step=v[offset+3*i+2];
      Sparse k(*data,"k"+std::to_string(matrix)+"_");
      auto index=std::make_pair(matrix,key);
      rebuilt[index]=std::make_unique<Solver>(k,e,step);steps[index]=step;
    }
    time=v[6];max_slip=v[7];first_slip=v[8];event_stage=int(v[9]);fault_started=v[10]!=0;
    offset=11;
    for(int i=0;i<nx;++i) {x[i]={v[offset],v[offset+1]};offset+=2;}
    for(auto* values:{&theta,&w,&ref_theta}) for(double& value:*values) value=v[offset++];
    for(int& value:masks) value=int(v[offset++]);
    for(auto* values:{&sign,&actual_open,&stage_actual}) for(double& value:*values) value=v[offset++];
    pset=data->get("stage"+std::to_string(event_stage)+"_pset");
    operating=data->get("stage"+std::to_string(event_stage)+"_operating");
    solvers=std::move(rebuilt);solver_steps=std::move(steps);
    for(size_t i=0;i<mechanical_power.size();++i)mechanical_power[i]=v[v.size()-WindSize()-mechanical_power.size()+i];
    if(wind)wind->Restore(Vec(v.end()-WindSize(),v.end()));
  }
  void Reset() override {
    if(wind)wind->Reset();
    event_stage = 0;
    fault_started=false;
    pset = data->get("pset");
    operating = Vec(ng,1.);
    stage_actual = Vec(stage_times.size(),-1.);
    x = complex_vector(data->get("initial"));
    time = 0;
    w = Vec(ng, 0);
    for (int i = 0; i < ng; ++i)
      theta[i] = std::arg(emf[i]);
    ref_theta = theta;
    masks = std::vector<int>(buses.size(), 0);
    actual_open = Vec(3 * buses.size(), -1);
    sign = Vec(actual_open.size(), 0);
    max_slip = 0;
    first_slip = -1;
    if(kind==34)mechanical_power=data->get("initial_mechanical_power");
    if((kind==33 || kind==34)) {Events();Project();}
  }
  void Step(const Vec &m, const Vec &d) override {
    double target = time + dt;
    const bool exact_interval=kind==33 || kind==34;
    while (time < target - (exact_interval?0.:1e-10)) {
      Events();
      bool near = duration > 0 &&
                  ((time >= fault_on - .002 - 1e-10 && time < fault_on + .03) ||
                   (time >= fault_on + duration - .002 - 1e-10 &&
                    time < fault_on + duration + .04));
      if((kind==33 || kind==34)) near=duration>0 && (Key()!=0 || std::abs(time-fault_on)<.03);
      double step = std::min(near ? std::min(h, .0001) : h, target - time);
      // Include the floating-point remainder in the last physical substep.
      // Dropping it at every decision accumulated a nanosecond-scale deficit.
      // Event boundaries below can still shorten this interval.
      if(exact_interval && target-time>step && target-time-step<=1e-10)
        step=target-time;
      for(double boundary:wind_exit) {
        double distance=boundary-time;
        if(distance>1e-14 && distance<step-1e-14)step=distance;
      }
      for(double boundary:wind_command_boundaries) {
        double distance=boundary-time;
        if(distance>1e-14 && distance<step-1e-14)step=distance;
      }
      for (double boundary : {fault_on, fault_on + duration}) {
        double distance = boundary - time;
        if (distance > 1e-10 && distance < step - 1e-10)
          step = distance;
      }
      for(double boundary: stage_times) {
        double distance=boundary-time;
        double epsilon=kind==34?1e-14:1e-10;
        if(distance>epsilon && distance<step-epsilon) step=distance;
      }
      if(kind==34) {
        auto next=std::upper_bound(switch_refinement_times.begin(),switch_refinement_times.end(),time+1e-14);
        if(next!=switch_refinement_times.end())step=std::min(step,*next-time);
      }
      // Plant33 keeps the exact remaining decision/event interval. Rounding
      // that interval accumulates carrier-time drift over long fault episodes.
      if((kind!=33 && kind!=34)) step = std::round(step * 1e10) / 1e10;
      Substep(step, m, d);
    }
  }
  void Slip() override {
    if(operating.empty() || ref_theta.empty()) return;
    double low=std::numeric_limits<double>::infinity(),high=-low;
    for(int i=0;i<ng;++i) if(operating[i]!=0.) {
      double displacement=theta[i]-ref_theta[i];
      low=std::min(low,displacement);high=std::max(high,displacement);
    }
    if(!std::isfinite(low)) throw std::runtime_error("No operating sources remain");
    double value=high-low; max_slip=std::max(max_slip,value);
    if(value>=2*pi && first_slip<0) first_slip=time;
  }
  void ApplyEndpointEvents() { Events(); }
  State Observe() override {
    auto s = Base();
    for(size_t i=0;i<sg_indices.size();++i)s.mechanical_power[sg_indices[i]]=mechanical_power[i];
    if(wind) {
      auto result=Wind(x,time,wind->State());
      s.wind_state=wind->Snapshot();
      for(const auto& port:result.diagnostics) {
        s.wind_power.push_back(port.power);s.wind_reactive.push_back(port.reactive);
        s.wind_frequency.push_back(port.derivative[1]/(2*pi));
        double square=0.,peak=0.;
        for(double current:port.current){square+=current*current;peak=std::max(peak,std::abs(current));}
        s.wind_current_rms.push_back(std::sqrt(square/3));s.wind_current_peak.push_back(peak);
      }
    }
    s.operating=operating;
    s.stage_actual=stage_actual;
    s.mask = Key() != 0;
    s.power = Power(x, time);
    s.voltage.resize(nb);
    auto r = Physical(x, time);
    for (int i = 0; i < nb; ++i)
      s.voltage[i] = vref * std::sqrt(2. / 3) *
                     rms3(r[3 * i], r[3 * i + 1], r[3 * i + 2]);
    s.source_voltage.resize(ng);
    for (int i = 0; i < ng; ++i)
      s.source_voltage[i] = s.voltage[gen_buses[i]];
    s.x.resize(2 * nx);
    for (int i = 0; i < nx; ++i) {
      s.x[2 * i] = x[i].real();
      s.x[2 * i + 1] = x[i].imag();
    }
    return s;
  }
};
} // namespace om
