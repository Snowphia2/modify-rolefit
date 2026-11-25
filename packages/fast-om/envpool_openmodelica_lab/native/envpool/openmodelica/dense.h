#pragma once
#include "envpool/openmodelica/data.h"
#include <cmath>
namespace om {
class DensePlant : public Plant {
  Vec x, sign;
  int mask = 0, method = 0;
  struct Snapshot {
    Vec x, theta, w;
  };
  std::shared_ptr<const Snapshot> initial;
  void PrepareWarmup() {
    static std::mutex mutex;
    static std::map<std::pair<std::shared_ptr<const Data>, int>,
                    std::shared_ptr<const Snapshot>>
        snapshots;
    std::lock_guard<std::mutex> lock(mutex);
    auto key = std::make_pair(data, int(fraction));
    if (!snapshots.count(key)) {
      x = data->get("f" + std::to_string(int(fraction)) + "_pre_x0");
      theta = Vec(ng, 0);
      w = Vec(ng, 0);
      for (int i = 0; i < std::llround(warmup / h); ++i)
        Substep(Current(true), h, baseline_m, baseline_d);
      snapshots[key] = std::make_shared<Snapshot>(Snapshot{x, theta, w});
    }
    initial = snapshots[key];
  }
  std::string Prefix(int state, double step) const {
    return "n" + std::to_string(state) + "_" +
           std::to_string(std::llround(step * 1e10)) + "_";
  }
  std::string Current(bool pre = false) const {
    return kind == 1 ? Prefix(mask, h)
                     : "f" + std::to_string(int(fraction)) +
                           (pre ? "_pre_" : "_post_");
  }
  Vec Source(const Vec &angle) {
    Vec u(30);
    for (int i = 0; i < 10; ++i)
      for (int p = 0; p < 3; ++p)
        u[3 * i + p] =
            17960.739030023095 * std::sin(angle[i] + (p == 0   ? 0
                                                      : p == 1 ? -2 * pi / 3
                                                               : 2 * pi / 3));
    return u;
  }
  Vec Output(const std::string &pre, const Vec &state, const Vec &u) {
    Vec dx(state.size()), du(30);
    auto &x0 = data->get(pre + "x0");
    auto &u0 = data->get(pre + "u0");
    for (size_t i = 0; i < dx.size(); ++i)
      dx[i] = state[i] - x0[i];
    for (int i = 0; i < 30; ++i)
      du[i] = u[i] - u0[i];
    auto y = multiply(data->get(pre + "c"), 180, nx, dx),
         b = multiply(data->get(pre + "d"), 180, 30, du);
    auto &y0 = data->get(pre + "y0");
    for (int i = 0; i < 180; ++i)
      y[i] += b[i] + y0[i];
    return y;
  }
  Vec Power(const std::string &pre, const Vec &state, const Vec &u) {
    auto y = Output(pre, state, u);
    Vec p(10);
    auto &ci = data->get(pre + "current_index");
    auto &vi = data->get(pre + "source_voltage_index");
    for (int i = 0; i < 10; ++i)
      for (int j = 0; j < 3; ++j)
        p[i] += y[int(ci[3 * i + j])] * y[int(vi[3 * i + j])];
    return p;
  }
  Vec Advance(const std::string &pre, const Vec &state, const Vec &us,
              const Vec &ue) {
    Vec dx(nx), du(30), dv(30);
    auto &x0 = data->get(pre + "x0");
    auto &u0 = data->get(pre + "u0");
    for (int i = 0; i < nx; ++i)
      dx[i] = state[i] - x0[i];
    for (int i = 0; i < 30; ++i) {
      du[i] = us[i] - u0[i];
      dv[i] = ue[i] - u0[i];
    }
    auto a = multiply(data->get(pre + "f"), nx, nx, dx),
         b = multiply(data->get(pre + "g_start"), nx, 30, du),
         c = multiply(data->get(pre + "g_end"), nx, 30, dv);
    auto &bias = data->get(pre + "bias");
    for (int i = 0; i < nx; ++i)
      a[i] = x0[i] + a[i] + b[i] + c[i] + bias[i];
    if (method == 0) {
      Vec qs(30), qe(30);
      for (int i = 0; i < 10; ++i)
        for (int p = 0; p < 3; ++p) {
          qs[3 * i + p] = (us[3 * i + (p + 2) % 3] - us[3 * i + (p + 1) % 3]) /
                          std::sqrt(3.);
          qe[3 * i + p] = (ue[3 * i + (p + 2) % 3] - ue[3 * i + (p + 1) % 3]) /
                          std::sqrt(3.);
        }
      auto cs = multiply(data->get(pre + "g_start_cos"), nx, 30, qs),
           ce = multiply(data->get(pre + "g_end_cos"), nx, 30, qe);
      for (int i = 0; i < nx; ++i)
        a[i] += cs[i] + ce[i];
    }
    return a;
  }
  void Substep(const std::string &pre, double step, const Vec &m,
               const Vec &d) {
    auto us = Source(theta), p = Power(pre, x, us);
    Vec accel(10), pred(10);
    for (int i = 0; i < 10; ++i) {
      accel[i] = ((pset[i] - p[i]) / 1e9 - d[i] * w[i]) / m[i];
      pred[i] = theta[i] + step * (omega + w[i]) + .5 * step * step * accel[i];
    }
    auto ue = Source(pred), xe = Advance(pre, x, us, ue),
         pe = Power(pre, xe, ue);
    for (int i = 0; i < 10; ++i) {
      double ae =
          ((pset[i] - pe[i]) / 1e9 - d[i] * (w[i] + step * accel[i])) / m[i];
      double we = w[i] + .5 * step * (accel[i] + ae);
      theta[i] += step * (omega + .5 * (w[i] + we));
      w[i] = we;
    }
    x = std::move(xe);
  }
  void Events() {
    if (time >= fault_on - 1e-10 && time < fault_on + .00005 && duration > 0)
      mask = 7;
    if (!(duration > 0 && time >= fault_on + duration - 1e-10 && mask != 0))
      return;
    auto y = Output(Prefix(mask, .0001), x, Source(theta));
    double v[3] = {y[99], y[100], y[101]}, g[3], sum = 0, denom = 1;
    // Python 参照的故障节点为 nodeVoltage[100:102]，索引按输出词表读取。
    auto &ni = data->get(Prefix(mask, .0001) + "fault_index");
    for (int p = 0; p < 3; ++p) {
      v[p] = y[int(ni[p])];
      g[p] = 1e-6 + ((mask & (1 << p)) ? 1000 : 0);
      sum += v[p] * g[p];
      denom += .01 * g[p];
    }
    double neutral = .01 * sum / denom;
    int original = mask;
    for (int p = 0; p < 3; ++p) {
      if (!(original & (1 << p)))
        continue;
      double current = (v[p] - neutral) * 1000, prior = sign[p];
      if (prior == 0)
        sign[p] = current >= 0 ? 1 : -1;
      if ((prior == 0 && current == 0) ||
          (prior != 0 && prior * current <= 0)) {
        mask &= ~(1 << p);
        actual_open[p] = time;
      }
    }
  }

public:
  DensePlant(std::shared_ptr<const Data> d, double h, double dt, double on,
             double dur, double fraction)
      : Plant(d, h, dt, on, dur, fraction) {
    if (ng != 10 || (kind != 0 && kind != 1))
      throw std::runtime_error("稠密后端配置无效");
    if (std::abs(data->scalar("h") - h) > 1e-12)
      throw std::runtime_error("积分步长与导出模型不一致");
    if (kind == 0) {
      method = data->scalar("method");
      warmup = data->scalar("warmup");
      PrepareWarmup();
    }
    Reset();
  }
  void Reset() override {
    if (kind == 0)
      PrepareWarmup();
    time = kind == 0 ? warmup : 0;
    mask = 0;
    max_slip = 0;
    first_slip = -1;
    actual_open = Vec(3, -1);
    sign = Vec(3, 0);
    if (kind == 0) {
      x = initial->x;
      theta = initial->theta;
      w = initial->w;
    } else {
      x = Vec(nx, 0);
      theta = Vec(ng, 0);
      w = Vec(ng, 0);
    }
    ref_theta = theta;
  }
  void Step(const Vec &m, const Vec &d) override {
    if (kind == 0) {
      for (int i = 0; i < std::llround(dt / h); ++i)
        Substep(Current(), h, m, d);
      time += dt;
      return;
    }
    double target = time + dt;
    while (time < target - 1e-10) {
      Events();
      double left = target - time;
      bool near =
          duration > 0 &&
          ((time >= fault_on - .002 - 1e-10 && time < fault_on + .02 - 1e-10) ||
           (time >= fault_on + duration - .002 - 1e-10 && mask != 0));
      double step = near || left < h - 1e-10 ? .0001 : h;
      Substep(Prefix(mask, step), step, m, d);
      time += step;
      Slip();
    }
  }
  State Observe() override {
    auto s = Base();
    auto pre = Current(kind == 0 && time <= warmup + 1e-12);
    auto y = Output(pre, x, Source(theta));
    s.x = x;
    s.power = Vec(ng);
    s.voltage = Vec(nb);
    s.source_voltage = Vec(ng);
    s.mask = mask;
    auto &ci = data->get(pre + "current_index");
    auto &vi = data->get(pre + "source_voltage_index");
    auto &ni = data->get(pre + "node_voltage_index");
    for (int i = 0; i < ng; ++i) {
      for (int p = 0; p < 3; ++p)
        s.power[i] += y[int(ci[3 * i + p])] * y[int(vi[3 * i + p])];
      s.source_voltage[i] =
          rms3(y[int(vi[3 * i])], y[int(vi[3 * i + 1])], y[int(vi[3 * i + 2])]);
    }
    for (int i = 0; i < nb; ++i)
      s.voltage[i] =
          rms3(y[int(ni[3 * i])], y[int(ni[3 * i + 1])], y[int(ni[3 * i + 2])]);
    return s;
  }
};
} // namespace om
