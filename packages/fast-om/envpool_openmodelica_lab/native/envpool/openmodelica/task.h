#pragma once
#include "envpool/openmodelica/data.h"
#include <array>
#include <deque>
namespace om {
struct TaskConfig {
  double horizon = 20, window = 2, sync = .01, oscillation = .01,
         angle_deg = .5, factor = 4, smoothing = .2, penalty = 1, gamma = .9995;
  double reward_scale = 100, max_spread = 2, max_frequency = 3,
         max_angle = 2 * pi, min_voltage = .2, failure_hold = .1;
  bool survival = false;
};
struct Result {
  Vec obs, critic, command, m, d, gd, metrics;
  State state;
  double reward = 0, raw_reward = 0, episode_return = 0, raw_return = 0,
         spread_hz = 0, min_voltage = 1, excursion = 0, max_spread = 0,
         episode_min_voltage = 1;
  bool terminated = false, truncated = false, invalid = false, success = false;
  int reason = 0, count = 0;
};
class Task {
  Plant &plant;
  TaskConfig cfg;
  State baseline, last_finite;
  Vec command, m, d;
  std::deque<double> errors;
  std::vector<Vec> fhistory, thistory;
  int count = 0, horizon, width;
  double episode_return = 0, raw_return = 0, hold = 0, max_spread = 0,
         min_v = 1;
  Vec gd = Vec(5, 0);
  bool Load() const { return plant.kind == 0 || plant.kind == 3; }
  static double Sigmoid(double x) {
    return x >= 0 ? 1 / (1 + std::exp(-x)) : std::exp(x) / (1 + std::exp(x));
  }
  static double Softplus(double x) {
    return std::max(x, 0.) + std::log1p(std::exp(-std::abs(x)));
  }
  double GD(double spread_hz) {
    errors.push_back(std::max(spread_hz / .01 - 1, 0.));
    if (errors.size() > 20)
      errors.pop_front();
    int end = std::max(0, int(errors.size()) - 10);
    double old = 0, recent = 0;
    for (int i = 0; i < int(errors.size()); ++i)
      (i < end ? old : recent) += errors[i] * errors[i];
    old = end ? std::sqrt(old / end) : 0;
    recent = std::sqrt(recent / (errors.size() - end));
    double g = std::log((recent + 1e-6) / (old + 1e-6)),
           stable = std::exp(-recent), nonstable = 1 - stable;
    double transient = nonstable * Sigmoid(-g),
           collapse = nonstable * Sigmoid(g),
           norm = stable + transient + collapse + 1e-8;
    gd = {recent, g, stable / norm, transient / norm, collapse / norm};
    return gd[2] * (-recent) + gd[3] * (-Softplus(g)) +
           gd[4] * (-recent - Softplus(g));
  }
  bool Finite(const State &s) {
    for (const Vec *a : {&s.frequency, &s.theta, &s.power, &s.voltage,
                         &s.source_voltage, &s.x})
      for (double v : *a)
        if (!std::isfinite(v))
          return false;
    return std::isfinite(s.time);
  }
  Vec Metrics() {
    double sync = 0, osc = 0, ang = 0;
    int n = plant.ng;
    for (auto &f : fhistory)
      sync = std::max(sync, spread(f));
    for (int i = 0; i < n; ++i) {
      double lo = 1e300, hi = -1e300;
      for (auto &f : fhistory) {
        lo = std::min(lo, f[i]);
        hi = std::max(hi, f[i]);
      }
      osc = std::max(osc, hi - lo);
      for (int j = 0; j < n; ++j) {
        lo = 1e300;
        hi = -1e300;
        for (auto &t : thistory) {
          double v = t[i] - t[j];
          lo = std::min(lo, v);
          hi = std::max(hi, v);
        }
        ang = std::max(ang, (hi - lo) * 180 / pi);
      }
    }
    return {sync, osc, ang};
  }
  Result Observation(State s) {
    Result r;
    r.state = s;
    r.command = command;
    r.m = m;
    r.d = d;
    r.count = count;
    r.gd = gd;
    r.episode_return = episode_return;
    r.raw_return = raw_return;
    r.max_spread = max_spread;
    r.episode_min_voltage = min_v;
    int n = plant.ng;
    double fm = 0, tm = 0;
    for (double v : s.frequency)
      fm += v / n;
    for (double v : s.theta)
      tm += v / n;
    if (Load()) {
      r.obs.resize(n * 28);
      r.critic.resize(n * 28 + plant.nb + 2);
      double baseline_mean = 0;
      for (double v : baseline.frequency)
        baseline_mean += v / n;
      int buses[10] = {38, 30, 31, 20, 33, 23, 34, 36, 37, 29};
      for (int i = 0; i < n; ++i) {
        double phase =
            s.theta[i] - s.theta[0] - (baseline.theta[i] - baseline.theta[0]);
        Vec local = {
            (s.frequency[i] - fm) / .1,
            (fm - baseline_mean) / .2,
            std::sin(phase),
            std::cos(phase),
            s.voltage[buses[i]] / std::max(baseline.voltage[buses[i]], 1.) - 1,
            (s.power[i] - baseline.power[i]) / 1e9,
            command[2 * i],
            command[2 * i + 1],
            double(count) / horizon,
            (s.frequency[i] - baseline.frequency[i]) / .2,
            spread(s.frequency) / .1,
            (s.time - 20) / 20,
            gd[0] / 10,
            s.power[i] / 1e9,
            gd[1],
            gd[2],
            gd[3],
            gd[4]};
        for (int j = 0; j < 28; ++j)
          r.obs[28 * i + j] =
              std::clamp(j < 18 ? local[j] : double(j - 18 == i), -20., 20.);
      }
      std::copy(r.obs.begin(), r.obs.end(), r.critic.begin());
      for (int i = 0; i < plant.nb; ++i)
        r.critic[n * 28 + i] = std::clamp(
            s.voltage[i] / std::max(baseline.voltage[i], 1.), 0., 3.);
      r.critic[n * 28 + plant.nb] = plant.fraction / 5;
      r.critic.back() = double(count) / horizon;
    } else {
      r.obs.resize(n * (11 + n));
      r.critic.resize(n * 11);
      for (int i = 0; i < n; ++i) {
        double phase = s.theta[i] - tm;
        Vec local = {(s.frequency[i] - 60) / 2,
                     (s.frequency[i] - fm) / .1,
                     std::sin(phase),
                     std::cos(phase),
                     s.power[i] / 1e9,
                     s.source_voltage[i] / 22000,
                     command[2 * i],
                     command[2 * i + 1],
                     double(s.mask != 0),
                     (cfg.horizon - s.time) / cfg.horizon,
                     s.time / cfg.horizon};
        for (int j = 0; j < 11; ++j) {
          r.obs[i * (11 + n) + j] = local[j];
          r.critic[i * 11 + j] = local[j];
        }
        for (int j = 0; j < n; ++j)
          r.obs[i * (11 + n) + 11 + j] = i == j;
      }
    }
    return r;
  }

public:
  Task(Plant &p, TaskConfig c)
      : plant(p), cfg(c), command(2 * p.ng), m(p.ng), d(p.ng) {
    horizon = std::llrint(cfg.horizon / plant.dt);
    width = std::llrint(cfg.window / plant.dt) + 1;
    if (horizon < 1 || width < 1)
      throw std::runtime_error("回合或历史窗口无效");
  }
  Result Reset() {
    plant.Reset();
    baseline = last_finite = plant.Observe();
    count = 0;
    episode_return = raw_return = hold = max_spread = 0;
    min_v = 1;
    errors.clear();
    gd = Vec(5, 0);
    command = Vec(2 * plant.ng, 0);
    m = plant.baseline_m;
    d = plant.baseline_d;
    fhistory = std::vector<Vec>(width, baseline.frequency);
    thistory = std::vector<Vec>(width, baseline.theta);
    return Observation(baseline);
  }
  Result Step(const Vec &action) {
    if (action.size() != command.size())
      throw std::runtime_error("动作维度无效");
    for (double v : action)
      if (!std::isfinite(v))
        throw std::runtime_error("动作含非有限数值");
    for (int i = 0; i < plant.ng; ++i) {
      command[2 * i] +=
          cfg.smoothing * (std::clamp(action[2 * i], -1., 1.) - command[2 * i]);
      command[2 * i + 1] +=
          cfg.smoothing *
          (std::clamp(action[2 * i + 1], -1., 1.) - command[2 * i + 1]);
      m[i] = plant.baseline_m[i] * std::pow(cfg.factor, command[2 * i]);
      d[i] = plant.baseline_d[i] * std::pow(cfg.factor, command[2 * i + 1]);
    }
    plant.Step(m, d);
    auto state = plant.Observe();
    ++count;
    bool invalid = !Finite(state);
    if (Load() && invalid)
      state = last_finite;
    bool terminated = false, truncated = false, success = false;
    int reason = 0;
    double reward = 0, raw = 0, minimum = 1, excursion = 0;
    Vec metrics(3, 0);
    double sp = spread(state.frequency);
    if (Load()) {
      minimum = 1e300;
      for (int i = 0; i < plant.nb; ++i)
        minimum = std::min(minimum, state.voltage[i] /
                                        std::max(baseline.voltage[i], 1.));
      for (int i = 0; i < plant.ng; ++i)
        excursion = std::max(excursion,
                             std::abs(state.theta[i] - state.theta[0] -
                                      (baseline.theta[i] - baseline.theta[0])));
      hold = (sp > cfg.max_spread || minimum < cfg.min_voltage)
                 ? hold + plant.dt
                 : 0;
      bool slip = excursion >= cfg.max_angle, extreme = false;
      for (double f : state.frequency)
        extreme |= std::abs(f - 60) > cfg.max_frequency;
      terminated = invalid || slip || extreme || hold >= cfg.failure_hold;
      truncated = count >= horizon && !terminated;
      raw = GD(sp);
      reward = std::clamp(raw / cfg.reward_scale, -1., 0.);
      if (terminated) {
        int remaining = std::max(horizon - count + 1, 1);
        reward = -(1 - std::pow(cfg.gamma, remaining)) / (1 - cfg.gamma);
      }
      if (terminated || truncated)
        reason = invalid ? 1 : slip ? 2 : extreme ? 3 : terminated ? 4 : 5;
      last_finite = state;
      max_spread = std::max(max_spread, sp);
      min_v = std::min(min_v, minimum);
    } else {
      fhistory[count % width] = state.frequency;
      thistory[count % width] = state.theta;
      bool slip = plant.first_slip >= 0, deadline = count >= horizon;
      terminated = slip || deadline;
      reward = plant.dt / cfg.horizon;
      if (terminated && !invalid) {
        if (deadline && !cfg.survival)
          metrics = Metrics();
        bool cleared = true;
        if (plant.kind == 2 && plant.duration != 0) {
          for (double t : state.actual_open)
            cleared &= t >= 0 && t <= cfg.horizon - cfg.window;
        }
        success = deadline && !slip &&
                  (cfg.survival || (cleared && metrics[0] < cfg.sync &&
                                    metrics[1] < cfg.oscillation &&
                                    metrics[2] < cfg.angle_deg));
        if (!success)
          reward -= cfg.penalty;
        reason = success ? (cfg.survival ? 6 : 7) : slip ? 2 : 8;
      }
    }
    episode_return += reward;
    raw_return += raw;
    auto r = Observation(state);
    r.reward = reward;
    r.raw_reward = raw;
    r.terminated = terminated;
    r.truncated = truncated;
    r.invalid = invalid;
    r.success = success;
    r.reason = reason;
    r.metrics = metrics;
    r.spread_hz = sp;
    r.min_voltage = minimum;
    r.excursion = excursion;
    return r;
  }
};
} // namespace om
