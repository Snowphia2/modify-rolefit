#pragma once
#include "envpool/openmodelica/data.h"
#include "envpool/openmodelica/dense.h"
#include "envpool/openmodelica/sparse.h"
#include "fmi2Functions.h"
#include <dlfcn.h>
#include <filesystem>
namespace om {
class FmuPlant : public Plant {
  void *lib = nullptr;
  fmi2Component component = nullptr;
  std::string root, guid;
  fmi2InstantiateTYPE *instantiate;
  fmi2FreeInstanceTYPE *free_instance;
  fmi2SetupExperimentTYPE *setup;
  fmi2EnterInitializationModeTYPE *enter;
  fmi2ExitInitializationModeTYPE *exit;
  fmi2SetRealTYPE *set_real;
  fmi2GetRealTYPE *get_real;
  fmi2DoStepTYPE *do_step;
  static std::mutex &LifecycleMutex() {
    static std::mutex m;
    return m;
  }
  static void Logger(fmi2ComponentEnvironment, fmi2String, fmi2Status,
                     fmi2String, fmi2String, ...) {}
  template <class T> T *Symbol(const char *name) {
    void *p = dlsym(lib, name);
    if (!p)
      throw std::runtime_error(std::string("FMU 缺少接口: ") + name);
    return reinterpret_cast<T *>(p);
  }
  void Status(fmi2Status status) {
    if (status > fmi2Warning)
      throw std::runtime_error("FMU 调用失败，状态: " + std::to_string(status));
  }
  Vec Read(const std::string &key) {
    auto &a = data->get(key);
    std::vector<fmi2ValueReference> vr(a.begin(), a.end());
    Vec out(a.size());
    Status(get_real(component, vr.data(), vr.size(), out.data()));
    return out;
  }
  void Set(const std::string &key, const Vec &value) {
    auto &a = data->get(key);
    std::vector<fmi2ValueReference> vr(a.begin(), a.end());
    Status(set_real(component, vr.data(), vr.size(), value.data()));
  }

public:
  FmuPlant(std::shared_ptr<const Data> d, double h, double dt, double on,
           double dur, double frac, const std::string &dir)
      : Plant(d, h, dt, on, dur, frac),
        root(std::filesystem::absolute(dir).string()) {
    std::ifstream f(root + "/guid.txt");
    std::getline(f, guid);
    lib = dlopen((root + "/binaries/linux64/MARLEnv.so").c_str(),
                 RTLD_NOW | RTLD_LOCAL);
    if (!lib)
      throw std::runtime_error(std::string("FMU 动态库加载失败: ") + dlerror());
    instantiate = Symbol<fmi2InstantiateTYPE>("fmi2Instantiate");
    free_instance = Symbol<fmi2FreeInstanceTYPE>("fmi2FreeInstance");
    setup = Symbol<fmi2SetupExperimentTYPE>("fmi2SetupExperiment");
    enter =
        Symbol<fmi2EnterInitializationModeTYPE>("fmi2EnterInitializationMode");
    exit = Symbol<fmi2ExitInitializationModeTYPE>("fmi2ExitInitializationMode");
    set_real = Symbol<fmi2SetRealTYPE>("fmi2SetReal");
    get_real = Symbol<fmi2GetRealTYPE>("fmi2GetReal");
    do_step = Symbol<fmi2DoStepTYPE>("fmi2DoStep");
    Reset();
  }
  ~FmuPlant() {
    std::lock_guard<std::mutex> lock(LifecycleMutex());
    if (component)
      free_instance(component);
    if (lib)
      dlclose(lib);
  }
  void Reset() override {
    std::lock_guard<std::mutex> lock(LifecycleMutex());
    if (component) {
      free_instance(component);
      component = nullptr;
    }
    fmi2CallbackFunctions cb{Logger, std::calloc, std::free, nullptr, nullptr};
    auto resources = "file://" + root + "/resources";
    static uint64_t sequence = 0;
    auto name = "envpool_" + std::to_string(++sequence);
    component = instantiate(name.c_str(), fmi2CoSimulation, guid.c_str(),
                            resources.c_str(), &cb, fmi2False, fmi2False);
    if (!component)
      throw std::runtime_error("FMU 实例初始化失败");
    Status(setup(component, fmi2True, 1e-2, 0, fmi2False, 0));
    Set("fraction", Vec{fraction});
    Set("stepTime", Vec{fault_on});
    Status(enter(component));
    Set("M_cmd", baseline_m);
    Set("D_cmd", baseline_d);
    Status(exit(component));
    time = 0;
    max_slip = 0;
    first_slip = -1;
    actual_open = Vec(3, -1);
    ref_theta = Read("theta");
  }
  void Step(const Vec &m, const Vec &d) override {
    Set("M_cmd", m);
    Set("D_cmd", d);
    for (int i = 0; i < std::llround(dt / h); ++i) {
      Status(do_step(component, time, h, fmi2True));
      time += h;
    }
    theta = Read("theta");
    Slip();
  }
  State Observe() override {
    auto s = Base();
    s.frequency = Read("omega");
    for (int i = 0; i < ng; ++i) {
      w[i] = s.frequency[i] - omega;
      s.frequency[i] /= 2 * pi;
    }
    s.theta = Read("theta");
    s.power = Read("P");
    s.voltage = Read("busRms");
    int indices[10] = {38, 30, 31, 20, 33, 23, 34, 36, 37, 29};
    s.source_voltage.resize(10);
    for (int i = 0; i < 10; ++i)
      s.source_voltage[i] = s.voltage[indices[i]];
    return s;
  }
};
inline std::unique_ptr<Plant> MakePlant(const std::string &file, double h,
                                        double dt, double on, double dur,
                                        double frac, const std::string &fmu) {
  auto data = Data::Load(file);
  int kind = data->scalar("kind");
  if (!(h > 0 && dt > 0 && std::abs(dt / h - std::round(dt / h)) < 1e-8 &&
        dur >= 0 && std::isfinite(dur)))
    throw std::runtime_error("时间参数无效");
  if (kind == 0 || kind == 1)
    return std::make_unique<DensePlant>(data, h, dt, on, dur, frac);
  if (kind == 2)
    return std::make_unique<SparsePlant>(data, h, dt, on, dur, frac);
  if (kind == 3)
    return std::make_unique<FmuPlant>(data, h, dt, on, dur, frac, fmu);
  throw std::runtime_error("未知后端");
}
} // namespace om
