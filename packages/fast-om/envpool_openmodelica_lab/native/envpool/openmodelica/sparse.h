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
  Solver(const Sparse &k, const Vec &e, double step)
      : pc(k.cols), pr(k.cols), n(k.cols) {
    std::vector<int> ptr(n + 1), idx;
    std::vector<doublecomplex> vals;
    constexpr double gamma = 0.29289321881345254;
    for (int c = 0; c < n; ++c) {
      ptr[c] = idx.size();
      bool diagonal = false;
      for (int j = k.ptr[c]; j < k.ptr[c + 1]; ++j) {
        int r = k.idx[j];
        auto z = -gamma * step * k.val[j];
        if (r == c) {
          z += e[c];
          diagonal = true;
        }
        idx.push_back(r);
        vals.push_back({z.real(), z.imag()});
      }
      if (!diagonal) {
        idx.push_back(c);
        vals.push_back({e[c], 0});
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
  Vec e, sign;
  std::vector<int> masks, buses, gen_buses, gen_index;
  std::map<int, std::unique_ptr<Sparse>> ks;
  Sparse b;
  std::map<std::pair<int, long long>, std::unique_ptr<Solver>> solvers;
  static constexpr double gamma = 0.29289321881345254;
  int Key() {
    int key = 0, f = 1;
    for (int m : masks) {
      key += m * f;
      f *= 8;
    }
    return key;
  }
  const Sparse &K() {
    int key = Key();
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
        out[i] += (2. / 3) * 1e8 * real[3 * gen_buses[i] + p] *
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
  void Events() {
    long long tick = std::llrint(time * 10000),
              on = std::llrint(fault_on * 10000),
              opening = on + std::llrint(duration * 10000);
    if (tick == on && duration > 0)
      std::fill(masks.begin(), masks.end(), 7);
    if (!(duration > 0 && tick >= opening && Key() != 0 &&
          std::abs(time * 10000 - tick) < 1e-5))
      return;
    auto real = Physical(x, time);
    constexpr double zref = 22000. * 22000. / 1e8;
    for (size_t j = 0; j < masks.size(); ++j) {
      double g[3], sum = 0, denom = 1;
      int original = masks[j];
      for (int p = 0; p < 3; ++p) {
        g[p] = zref * (1e-6 + ((original & (1 << p)) ? 1000 : 0));
        sum += real[3 * (buses[j] - 1) + p] * g[p];
        denom += (.01 / zref) * g[p];
      }
      double neutral = (.01 / zref) * sum / denom;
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
  void Substep(double step, const Vec &m, const Vec &d) {
    const auto &k = K();
    auto key = std::make_pair(Key(), std::llround(step * 1e10));
    if (!solvers.count(key))
      solvers[key] = std::make_unique<Solver>(k, e, step);
    auto &solver = *solvers[key];
    auto p = Power(x, time);
    Vec accel(ng), angle_end(ng), angle_stage(ng);
    for (int i = 0; i < ng; ++i) {
      accel[i] = ((pset[i] - p[i]) / 1e9 - d[i] * w[i]) / m[i];
      angle_end[i] =
          theta[i] + step * (omega + w[i]) + .5 * step * step * accel[i];
      angle_stage[i] = theta[i] + gamma * step * (omega + w[i]) +
                       .5 * (gamma * step) * (gamma * step) * accel[i];
    }
    auto fs = b.Multiply(Source(angle_stage, time + gamma * step)),
         fe = b.Multiply(Source(angle_end, time + step));
    CVec ez(nx), rhs(nx);
    for (int i = 0; i < nx; ++i) {
      ez[i] = e[i] * x[i];
      rhs[i] = ez[i] + gamma * step * fs[i];
    }
    auto stage = solver.Solve(rhs), ks = k.Multiply(stage);
    for (int i = 0; i < nx; ++i)
      rhs[i] =
          ez[i] + step * (1 - gamma) * (ks[i] + fs[i]) + gamma * step * fe[i];
    auto end = solver.Solve(rhs);
    auto pe = Power(end, time + step);
    for (int i = 0; i < ng; ++i) {
      double ae =
          ((pset[i] - pe[i]) / 1e9 - d[i] * (w[i] + step * accel[i])) / m[i];
      double we = w[i] + .5 * step * (accel[i] + ae);
      theta[i] += step * (omega + .5 * (w[i] + we));
      w[i] = we;
    }
    x = std::move(end);
    time += step;
    Slip();
  }

public:
  SparsePlant(std::shared_ptr<const Data> d, double h, double dt, double on,
              double dur, double frac)
      : Plant(d, h, dt, on, dur, frac), b(*d, "b_") {
    e = data->get("e");
    emf = complex_vector(data->get("emf"));
    for (double v : data->get("fault_buses"))
      buses.push_back(v);
    for (double v : data->get("gen_buses"))
      gen_buses.push_back(v);
    for (double v : data->get("gen_index"))
      gen_index.push_back(v);
    Reset();
  }
  void Reset() override {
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
  }
  void Step(const Vec &m, const Vec &d) override {
    double target = time + dt;
    while (time < target - 1e-10) {
      Events();
      bool near = duration > 0 &&
                  ((time >= fault_on - .002 - 1e-10 && time < fault_on + .03) ||
                   (time >= fault_on + duration - .002 - 1e-10 &&
                    time < fault_on + duration + .04));
      double step = std::min(near ? std::min(h, .0001) : h, target - time);
      for (double boundary : {fault_on, fault_on + duration}) {
        double distance = boundary - time;
        if (distance > 1e-10 && distance < step - 1e-10)
          step = distance;
      }
      step = std::round(step * 1e10) / 1e10;
      Substep(step, m, d);
    }
  }
  State Observe() override {
    auto s = Base();
    s.mask = Key() != 0;
    s.power = Power(x, time);
    s.voltage.resize(nb);
    auto r = Physical(x, time);
    for (int i = 0; i < nb; ++i)
      s.voltage[i] = 22000 * std::sqrt(2. / 3) *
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
