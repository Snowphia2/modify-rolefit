#pragma once
#include "envpool/core/async_envpool.h"
#include "envpool/core/env.h"
#include "envpool/openmodelica/dense.h"
#include "envpool/openmodelica/fmu.h"
#include "envpool/openmodelica/sparse.h"
#include "envpool/openmodelica/task.h"
namespace om {
class Fns {
public:
  static auto DefaultConfig() {
    return MakeDict(
        "model_file"_.Bind(std::string()), "fmu_dir"_.Bind(std::string()),
        "h"_.Bind(.001), "dt"_.Bind(.01), "fault_on"_.Bind(10.),
        "durations"_.Bind(Vec{.7}), "fractions"_.Bind(Vec{3}),
        "horizon_s"_.Bind(20.), "survival_only"_.Bind(false),
        "window_s"_.Bind(2.), "sync_hz"_.Bind(.01), "oscillation_hz"_.Bind(.01),
        "angle_deg"_.Bind(.5), "action_factor"_.Bind(4.), "smoothing"_.Bind(.2),
        "failure_penalty"_.Bind(1.), "gamma"_.Bind(.9995),
        "reward_scale"_.Bind(100.), "max_spread_hz"_.Bind(2.),
        "max_frequency_deviation_hz"_.Bind(3.),
        "max_angle_excursion_rad"_.Bind(2 * pi), "min_voltage_ratio"_.Bind(.2),
        "failure_hold_s"_.Bind(.1));
  }
  template <class C> static auto StateSpec(const C &conf) {
    auto d = Data::Load(conf["model_file"_]);
    int n = d->scalar("ng"), nb = d->scalar("nb"), nx = d->scalar("nx"),
        kind = d->scalar("kind");
    bool load = kind == 0 || kind == 3;
    int dim = load ? 28 : 11 + n, critic = load ? n * 28 + nb + 2 : n * 11;
    return MakeDict(
        "obs"_.Bind(Spec<float>({n, dim})),
        "info:critic"_.Bind(Spec<float>({critic})),
        "info:frequency"_.Bind(Spec<double>({n})),
        "info:theta"_.Bind(Spec<double>({n})),
        "info:power"_.Bind(Spec<double>({n})),
        "info:voltage"_.Bind(Spec<double>({nb})),
        "info:source_voltage"_.Bind(Spec<double>({n})),
        "info:x"_.Bind(Spec<double>({std::max(1, kind == 2 ? 2 * nx : nx)})),
        "info:command"_.Bind(Spec<double>({n, 2})),
        "info:M"_.Bind(Spec<double>({n})), "info:D"_.Bind(Spec<double>({n})),
        "info:actual_open"_.Bind(Spec<double>(
            {kind == 2 ? int(d->get("fault_buses").size()) * 3 : 3})),
        "info:time"_.Bind(Spec<double>({})),
        "info:duration"_.Bind(Spec<double>({})),
        "info:fraction"_.Bind(Spec<double>({})),
        "info:delta_omega"_.Bind(Spec<double>({n})),
        "info:mask"_.Bind(Spec<int>({})),
        "info:first_slip"_.Bind(Spec<double>({})),
        "info:max_slip"_.Bind(Spec<double>({})),
        "info:invalid_transition"_.Bind(Spec<bool>({})),
        "info:terminated"_.Bind(Spec<bool>({})),
        "info:truncated"_.Bind(Spec<bool>({})),
        "info:reason"_.Bind(Spec<int>({})),
        "info:success"_.Bind(Spec<bool>({})),
        "info:episode_return"_.Bind(Spec<double>({})),
        "info:raw_return"_.Bind(Spec<double>({})),
        "info:count"_.Bind(Spec<int>({})), "info:gd"_.Bind(Spec<double>({5})),
        "info:metrics"_.Bind(Spec<double>({3})),
        "info:raw_reward"_.Bind(Spec<double>({})),
        "info:spread_hz"_.Bind(Spec<double>({})),
        "info:min_voltage_ratio"_.Bind(Spec<double>({})),
        "info:angle_excursion_rad"_.Bind(Spec<double>({})),
        "info:max_spread_hz"_.Bind(Spec<double>({})),
        "info:episode_min_voltage_ratio"_.Bind(Spec<double>({})),
        "info:solver_error"_.Bind(Spec<bool>({})));
  }
  template <class C> static auto ActionSpec(const C &conf) {
    int n = Data::Load(conf["model_file"_])->scalar("ng");
    return MakeDict("action"_.Bind(Spec<double>({n, 2}, {-1., 1.})));
  }
};
using VSGSpec = EnvSpec<Fns>;
class VSG : public Env<VSGSpec> {
  std::unique_ptr<Plant> plant;
  std::unique_ptr<Task> task;
  Result result;
  bool solver_error = false;
  template <class T> void Copy(TArray<T> a, const Vec &v) {
    a.Fill(0);
    if (v.size())
      std::copy(v.begin(), v.end(), static_cast<T *>(a.Data()));
  }
  void Write() {
    auto s = Allocate();
    Copy(s["obs"_], result.obs);
    Copy(s["info:critic"_], result.critic);
    Copy(s["info:frequency"_], result.state.frequency);
    Copy(s["info:theta"_], result.state.theta);
    Copy(s["info:power"_], result.state.power);
    Copy(s["info:voltage"_], result.state.voltage);
    Copy(s["info:source_voltage"_], result.state.source_voltage);
    Copy(s["info:x"_], result.state.x);
    Copy(s["info:command"_], result.command);
    Copy(s["info:M"_], result.m);
    Copy(s["info:D"_], result.d);
    Copy(s["info:actual_open"_], result.state.actual_open);
    Copy(s["info:gd"_], result.gd);
    Copy(s["info:metrics"_], result.metrics);
    s["reward"_][0] = result.reward;
    s["trunc"_] = result.truncated;
    s["discount"_] = result.terminated ? 0.f : 1.f;
    s["info:time"_] = result.state.time;
    s["info:duration"_] = plant->duration;
    s["info:fraction"_] = plant->fraction;
    Copy(s["info:delta_omega"_], plant->w);
    s["info:mask"_] = result.state.mask;
    s["info:first_slip"_] = result.state.first_slip;
    s["info:max_slip"_] = result.state.max_slip;
    s["info:invalid_transition"_] = result.invalid;
    s["info:terminated"_] = result.terminated;
    s["info:truncated"_] = result.truncated;
    s["info:reason"_] = result.reason;
    s["info:success"_] = result.success;
    s["info:episode_return"_] = result.episode_return;
    s["info:raw_return"_] = result.raw_return;
    s["info:count"_] = result.count;
    s["info:raw_reward"_] = result.raw_reward;
    s["info:spread_hz"_] = result.spread_hz;
    s["info:min_voltage_ratio"_] = result.min_voltage;
    s["info:angle_excursion_rad"_] = result.excursion;
    s["info:max_spread_hz"_] = result.max_spread;
    s["info:episode_min_voltage_ratio"_] = result.episode_min_voltage;
    s["info:solver_error"_] = solver_error;
  }

public:
  VSG(const VSGSpec &spec, int id) : Env(spec, id) {
    auto &c = spec.config;
    if (c["max_num_players"_] != 1)
      throw std::runtime_error(
          "每个环境以联合动作推进一份电网，max_num_players 应为 1");
    auto &durations = c["durations"_];
    auto &fractions = c["fractions"_];
    if (durations.empty() || fractions.empty())
      throw std::runtime_error("场景参数为空");
    plant = MakePlant(c["model_file"_], c["h"_], c["dt"_], c["fault_on"_],
                      durations[id % durations.size()],
                      fractions[id % fractions.size()], c["fmu_dir"_]);
    TaskConfig t;
    t.horizon = c["horizon_s"_];
    t.survival = c["survival_only"_];
    t.window = c["window_s"_];
    t.sync = c["sync_hz"_];
    t.oscillation = c["oscillation_hz"_];
    t.angle_deg = c["angle_deg"_];
    t.factor = c["action_factor"_];
    t.smoothing = c["smoothing"_];
    t.penalty = c["failure_penalty"_];
    t.gamma = c["gamma"_];
    t.reward_scale = c["reward_scale"_];
    t.max_spread = c["max_spread_hz"_];
    t.max_frequency = c["max_frequency_deviation_hz"_];
    t.max_angle = c["max_angle_excursion_rad"_];
    t.min_voltage = c["min_voltage_ratio"_];
    t.failure_hold = c["failure_hold_s"_];
    task = std::make_unique<Task>(*plant, t);
    result = task->Reset();
  }
  void Reset() override {
    try {
      result = task->Reset();
      solver_error = false;
    } catch (const std::exception &) {
      result.invalid = true;
      result.terminated = true;
      result.reason = 9;
      solver_error = true;
    }
    Write();
  }
  void Step(const Action &action) override {
    auto &a = action["action"_];
    auto *ptr = static_cast<const double *>(a.Data());
    Vec values(ptr, ptr + a.size);
    try {
      result = task->Step(values);
    } catch (const std::exception &) {
      result.invalid = true;
      result.terminated = true;
      result.reason = 9;
      solver_error = true;
    }
    Write();
  }
  void SetScenario(double duration, double fraction) {
    plant->duration = duration;
    plant->fraction = fraction;
  }
  double Duration() const { return plant->duration; }
  double Fraction() const { return plant->fraction; }
  int Kind() const { return plant->kind; }
  bool IsDone() override { return result.terminated || result.truncated; }
};
class VSGPool : public AsyncEnvPool<VSG> {
public:
  using AsyncEnvPool<VSG>::AsyncEnvPool;
  void SetScenarios(const std::vector<int> &ids, const Vec &durations,
                    const Vec &fractions) {
    if (!is_sync_ || stepping_env_num_ != 0)
      throw std::runtime_error("场景修改要求同步模式且已经接收全部结果");
    if ((!durations.empty() && durations.size() != ids.size()) ||
        (!fractions.empty() && fractions.size() != ids.size()))
      throw std::runtime_error("场景数组维度无效");
    std::vector<bool> seen(num_envs_, false);
    for (size_t i = 0; i < ids.size(); ++i) {
      int id = ids[i];
      if (id < 0 || size_t(id) >= num_envs_ || seen[id])
        throw std::runtime_error("环境编号无效或重复");
      seen[id] = true;
      if (!durations.empty() &&
          (!std::isfinite(durations[i]) || durations[i] < 0))
        throw std::runtime_error("故障时长无效");
      if (!fractions.empty() &&
          (!std::isfinite(fractions[i]) ||
           (envs_[id]->Kind() == 0 &&
            (fractions[i] != 3 && fractions[i] != 4 && fractions[i] != 5))))
        throw std::runtime_error("负荷场景无效");
    }
    for (size_t i = 0; i < ids.size(); ++i) {
      auto &env = envs_[ids[i]];
      env->SetScenario(durations.empty() ? env->Duration() : durations[i],
                       fractions.empty() ? env->Fraction() : fractions[i]);
    }
  }
};
} // namespace om
