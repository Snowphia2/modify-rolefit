#include "envpool/openmodelica/openmodelica.h"
#include "envpool/core/py_envpool.h"
using VSGEnvSpec = PyEnvSpec<om::VSGSpec>;
using VSGEnvPool = PyEnvPool<om::VSGPool>;
struct PlantProbe {
  std::unique_ptr<om::Plant> plant;
  PlantProbe(const std::string &model, double h, double dt, double on,
             double duration, double fraction, const std::string &fmu)
      : plant(om::MakePlant(model, h, dt, on, duration, fraction, fmu)) {}
  py::dict Observe() {
    auto s = plant->Observe();
    py::dict d;
    d["frequency"] = s.frequency;
    d["theta"] = s.theta;
    d["power"] = s.power;
    d["voltage"] = s.voltage;
    d["time"] = s.time;
    return d;
  }
  py::dict Step(const om::Vec &m, const om::Vec &d) {
    plant->Step(m, d);
    return Observe();
  }
};
PYBIND11_MODULE(openmodelica_envpool, m) {
  REGISTER(m, VSGEnvSpec, VSGEnvPool)
  py::reinterpret_borrow<py::class_<VSGEnvPool>>(m.attr("_VSGEnvPool"))
      .def("_set_scenarios", &VSGEnvPool::SetScenarios);
  py::class_<PlantProbe>(m, "PlantProbe")
      .def(py::init<const std::string &, double, double, double, double, double,
                    const std::string &>())
      .def("observe", &PlantProbe::Observe)
      .def("step", &PlantProbe::Step);
}
