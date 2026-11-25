#pragma once
#include <algorithm>
#include <complex>
#include <cstdint>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
namespace om {
using Vec = std::vector<double>;
using CVec = std::vector<std::complex<double>>;
constexpr double pi = 3.14159265358979323846, omega = 120 * pi;
struct Array {
  std::vector<uint64_t> shape;
  Vec v;
};
class Data {
public:
  std::map<std::string, Array> arrays;
  explicit Data(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    char magic[8];
    f.read(magic, 8);
    if (!f || std::string(magic, 8) != "VSGARR01")
      throw std::runtime_error("模型数组文件无效: " + path);
    auto integer = [&]() {
      uint64_t x;
      f.read(reinterpret_cast<char *>(&x), 8);
      if (!f)
        throw std::runtime_error("模型文件不完整");
      return x;
    };
    auto count = integer();
    for (uint64_t i = 0; i < count; ++i) {
      auto len = integer(), nd = integer();
      if (len > 4096 || nd > 8)
        throw std::runtime_error("模型文件结构无效");
      std::string name(len, ' ');
      f.read(name.data(), len);
      Array a;
      uint64_t size = 1;
      for (uint64_t j = 0; j < nd; ++j) {
        auto dim = integer();
        a.shape.push_back(dim);
        size *= dim;
      }
      if (size > 100000000)
        throw std::runtime_error("模型数组过大");
      a.v.resize(size);
      f.read(reinterpret_cast<char *>(a.v.data()), size * 8);
      if (!f)
        throw std::runtime_error("模型数组不完整");
      arrays.emplace(name, std::move(a));
    }
  }
  const Vec &get(const std::string &s) const { return arrays.at(s).v; }
  bool has(const std::string &s) const { return arrays.count(s); }
  double scalar(const std::string &s) const { return get(s).at(0); }
  static std::shared_ptr<const Data> Load(const std::string &path) {
    static std::mutex mu;
    static std::map<std::string, std::weak_ptr<const Data>> cache;
    std::lock_guard<std::mutex> lock(mu);
    auto p = cache[path].lock();
    if (!p) {
      p = std::make_shared<Data>(path);
      cache[path] = p;
    }
    return p;
  }
};
extern "C" void scipy_cblas_dgemv(int, int, int, int, double, const double *,
                                  int, const double *, int, double, double *,
                                  int);
inline Vec multiply(const Vec &a, int rows, int cols, const Vec &x) {
  Vec y(rows);
  scipy_cblas_dgemv(101, 111, rows, cols, 1., a.data(), cols, x.data(), 1, 0.,
                    y.data(), 1);
  return y;
}
inline double spread(const Vec &a) {
  auto m = std::minmax_element(a.begin(), a.end());
  return *m.second - *m.first;
}
inline double rms3(double a, double b, double c) {
  return std::sqrt(((a - b) * (a - b) + (b - c) * (b - c) + (c - a) * (c - a)) /
                   3);
}
inline CVec complex_vector(const Vec &a) {
  CVec v(a.size() / 2);
  for (size_t i = 0; i < v.size(); ++i)
    v[i] = {a[2 * i], a[2 * i + 1]};
  return v;
}
struct State {
  Vec frequency, theta, power, voltage, source_voltage, x, actual_open, operating, stage_actual,mechanical_power;
  Vec wind_state,wind_power,wind_reactive,wind_frequency,wind_current_rms,wind_current_peak;
  double time = 0, max_slip = 0, first_slip = -1;
  int mask = 0;
};
class Plant {
public:
  int ng, nb, nx, kind;
  double h, dt, fault_on, duration, fraction, warmup = 0;
  Vec baseline_m, baseline_d, pset, theta, w;
  double time = 0, max_slip = 0, first_slip = -1;
  Vec ref_theta, actual_open;
  std::shared_ptr<const Data> data;
  Plant(std::shared_ptr<const Data> d, double step, double decision, double on,
        double dur, double frac)
      : ng(d->scalar("ng")), nb(d->scalar("nb")), nx(d->scalar("nx")),
        kind(d->scalar("kind")), h(step), dt(decision), fault_on(on),
        duration(dur), fraction(frac), data(d) {
    if (d->has("baseline_M")) {
      baseline_m = d->get("baseline_M");
      baseline_d = d->get("baseline_D");
      pset = d->get("pset");
    } else {
      baseline_m = Vec(ng, .02);
      baseline_d = Vec(ng, .2);
    }
    theta.resize(ng);
    w.resize(ng);
    ref_theta.resize(ng);
  }
  virtual ~Plant() = default;
  virtual void Reset() = 0;
  virtual State Observe() = 0;
  virtual void Step(const Vec &m, const Vec &damping) = 0;
  virtual Vec Snapshot() const = 0;
  virtual void ValidateSnapshot(const Vec &values) const = 0;
  virtual void Restore(const Vec &values) = 0;
  virtual void ApplyEndpointEvents() {}
  virtual void Slip() {
    Vec displacement(ng);
    for (int i = 0; i < ng; ++i)
      displacement[i] = theta[i] - ref_theta[i];
    double s = spread(displacement);
    max_slip = std::max(max_slip, s);
    if (s >= 2 * pi && first_slip < 0)
      first_slip = time;
  }
  State Base() {
    State s;
    s.mechanical_power=Vec(ng,0.);
    s.frequency.resize(ng);
    for (int i = 0; i < ng; ++i)
      s.frequency[i] = 60 + w[i] / (2 * pi);
    s.theta = theta;
    s.time = time;
    s.max_slip = max_slip;
    s.first_slip = first_slip;
    s.actual_open = actual_open;
    return s;
  }
};
} // namespace om
