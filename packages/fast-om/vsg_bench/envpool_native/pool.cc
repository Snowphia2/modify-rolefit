#include "envpool/core/async_envpool.h"
#include "envpool/core/env.h"
#include "envpool/core/py_envpool.h"
#include "envpool/openmodelica/sparse.h"
#include "envpool/openmodelica/dense.h"
namespace om {
class BenchFns {
public:
 static auto DefaultConfig() {
  return MakeDict("model_file"_.Bind(std::string()), "model_files"_.Bind(std::vector<std::string>()), "h"_.Bind(.0001),
    "dt"_.Bind(.01), "fault_on"_.Bind(10.), "duration"_.Bind(0.));
 }
 template<class C> static auto StateSpec(const C& c) {
  auto d=Data::Load(c["model_file"_]); int n=d->scalar("ng"), nb=d->scalar("nb"), nx=d->scalar("nx");
  size_t stages=d->get("stage_times").size();
  int nw=d->has("wind_buses") ? d->get("wind_buses").size() : 0;
  for(const auto& file:c["model_files"_]) {
    auto model=Data::Load(file);
    if(model->scalar("ng")!=n || model->scalar("nb")!=nb || model->scalar("nx")!=nx ||
       model->scalar("kind")!=d->scalar("kind") || model->get("fault_buses").size()!=d->get("fault_buses").size() ||
       (model->has("wind_buses") ? model->get("wind_buses").size() : 0)!=size_t(nw))
      throw std::runtime_error("Pool models must share one electrical shape/map family");
    stages=std::max(stages,model->get("stage_times").size());
  }
  return MakeDict("obs"_.Bind(Spec<double>({n,3})),
    "info:frequency"_.Bind(Spec<double>({n})), "info:theta"_.Bind(Spec<double>({n})),
    "info:power"_.Bind(Spec<double>({n})), "info:voltage"_.Bind(Spec<double>({nb})),
    "info:mechanical_power"_.Bind(Spec<double>({n})),
    "info:wind_state"_.Bind(Spec<double>({7*nw})),
    "info:wind_power"_.Bind(Spec<double>({nw})),
    "info:wind_reactive"_.Bind(Spec<double>({nw})),
    "info:wind_frequency"_.Bind(Spec<double>({nw})),
    "info:wind_current_rms"_.Bind(Spec<double>({nw})),
    "info:wind_current_peak"_.Bind(Spec<double>({nw})),
    "info:x"_.Bind(Spec<double>({2*nx})), "info:time"_.Bind(Spec<double>({})),
    "info:actual_open"_.Bind(Spec<double>({int(d->get("fault_buses").size())*3})),
    "info:first_slip"_.Bind(Spec<double>({})), "info:max_slip"_.Bind(Spec<double>({})),
    "info:operating"_.Bind(Spec<double>({n})),
    "info:stage_actual"_.Bind(Spec<double>({int(stages)})),
    "info:model_id"_.Bind(Spec<int>({})),
    "info:mask"_.Bind(Spec<int>({})), "info:solver_error"_.Bind(Spec<bool>({})));
 }
 template<class C> static auto ActionSpec(const C& c) {
  return MakeDict("action"_.Bind(Spec<double>({int(Data::Load(c["model_file"_])->scalar("ng")),2}, {0.,std::numeric_limits<double>::infinity()})));
 }
};
using BenchSpec=EnvSpec<BenchFns>;
class BenchEnv: public Env<BenchSpec> {
 std::unique_ptr<Plant> plant;
 om::State result;
 bool error=false;
 int model_id=0;
 template<class T> void Copy(TArray<T> a, const Vec& v) { a.Fill(0);std::copy(v.begin(),v.end(),static_cast<T*>(a.Data())); }
 void Write() {
  auto s=Allocate();
  Copy(s["info:frequency"_],result.frequency); Copy(s["info:theta"_],result.theta);
  Copy(s["info:power"_],result.power); Copy(s["info:voltage"_],result.voltage);
  Copy(s["info:mechanical_power"_],result.mechanical_power);
  Copy(s["info:wind_state"_],result.wind_state);Copy(s["info:wind_power"_],result.wind_power);
  Copy(s["info:wind_reactive"_],result.wind_reactive);Copy(s["info:wind_frequency"_],result.wind_frequency);
  Copy(s["info:wind_current_rms"_],result.wind_current_rms);Copy(s["info:wind_current_peak"_],result.wind_current_peak);
  Copy(s["info:operating"_],result.operating); Copy(s["info:stage_actual"_],result.stage_actual);
  Copy(s["info:x"_],result.x); Copy(s["info:actual_open"_],result.actual_open);
  auto* obs=static_cast<double*>(s["obs"_].Data());
  for(int i=0;i<plant->ng;++i) {obs[3*i]=result.frequency[i];obs[3*i+1]=result.theta[i];obs[3*i+2]=result.power[i];}
  s["info:model_id"_]=model_id;
  s["info:time"_]=result.time; s["info:first_slip"_]=result.first_slip;
  s["info:max_slip"_]=result.max_slip; s["info:mask"_]=result.mask;
  s["info:solver_error"_]=error; s["reward"_][0]=0.f; s["trunc"_]=false; s["discount"_]=1.f;
 }
public:
 BenchEnv(const BenchSpec& spec,int id):Env(spec,id) {
  auto& c=spec.config;
  if(c["max_num_players"_]!=1) throw std::runtime_error("One joint action per grid required");
  SetModel(c["model_files"_].empty() ? 0 : id % c["model_files"_].size());
 }
 struct Prepared {
  std::unique_ptr<Plant> plant;
  om::State result;
  int model_id;
 };
 Prepared PrepareModel(int index) {
  auto& c=spec_.config;
  const auto& files=c["model_files"_];
  if(index<0 || (files.empty() ? index!=0 : size_t(index)>=files.size())) throw std::runtime_error("Invalid model index");
  auto d=Data::Load(files.empty() ? c["model_file"_] : files[index]);
  double h=files.empty() ? c["h"_] : d->scalar("integration_s");
  double dt=files.empty() ? c["dt"_] : d->scalar("decision_s");
  double on=files.empty() ? c["fault_on"_] : d->scalar("fault_on");
  double duration=files.empty() ? c["duration"_] : d->scalar("fault_duration");
  if(!(h>0 && h<=.001 && dt>0) || std::abs(dt/h-std::round(dt/h))>1e-8)
    throw std::runtime_error("Invalid integration/decision intervals");
  auto base=Data::Load(c["model_file"_]);
  if(d->scalar("ng")!=base->scalar("ng") || d->scalar("nb")!=base->scalar("nb") ||
     d->scalar("nx")!=base->scalar("nx") || d->scalar("kind")!=base->scalar("kind"))
    throw std::runtime_error("Replacement model shape differs");
  std::unique_ptr<Plant> replacement;
  if(d->scalar("kind")==1)replacement=std::make_unique<DensePlant>(d,h,dt,on,duration,0.);
  else if(d->scalar("kind")==2 || d->scalar("kind")==33 || d->scalar("kind")==34)replacement=std::make_unique<SparsePlant>(d,h,dt,on,duration,0.);
  else throw std::runtime_error("Unsupported benchmark electrical model kind");
  auto observed=replacement->Observe();
  return Prepared{std::move(replacement),std::move(observed),index};

 }
 void Commit(Prepared value) {plant=std::move(value.plant);result=std::move(value.result);model_id=value.model_id;error=false;}
 void SetModel(int index) {Commit(PrepareModel(index));}
 Prepared PrepareRestore(int index,const Vec& values) {
  auto prepared=PrepareModel(index);prepared.plant->Restore(values);prepared.result=prepared.plant->Observe();
  for(auto* array:{&prepared.result.frequency,&prepared.result.theta,&prepared.result.power,&prepared.result.voltage,&prepared.result.x})
   for(double value:*array) if(!std::isfinite(value)) throw std::runtime_error("Snapshot produces nonfinite observations");
  return prepared;
 }
 void Reset() override {plant->Reset();result=plant->Observe();error=false;Write();}
 void Step(const Action& a) override {
  auto& v=a["action"_]; auto* p=static_cast<const double*>(v.Data());Vec m(plant->ng),d(plant->ng);
  try {
   for(int i=0;i<plant->ng;++i) {m[i]=p[2*i];d[i]=p[2*i+1];if(!std::isfinite(m[i]) || !std::isfinite(d[i]) || m[i]<=0 || d[i]<0) throw std::runtime_error("Invalid physical M/D");}
   plant->Step(m,d);plant->ApplyEndpointEvents();result=plant->Observe();
   for(auto* values:{&result.frequency,&result.theta,&result.power,&result.x,&result.voltage})
    for(double value:*values) if(!std::isfinite(value)) throw std::runtime_error("Nonfinite electrical transition");
  } catch(const std::exception&) {error=true;}
  Write();
 }
 Vec Snapshot() const {if(error) throw std::runtime_error("Cannot snapshot invalid transition");return plant->Snapshot();}
 void ValidateSnapshot(const Vec& values) const {plant->ValidateSnapshot(values);}
 void Restore(const Vec& values) {plant->Restore(values);result=plant->Observe();error=false;}
 om::State Observe() {if(error) throw std::runtime_error("Invalid transition cannot be observed");return plant->Observe();}
 int ModelId() const {return model_id;}
 bool IsDone() override {return false;}
};
class BenchPool: public AsyncEnvPool<BenchEnv> {
 void Ready() const {if(!is_sync_ || stepping_env_num_!=0) throw std::runtime_error("Snapshot requires idle synchronous pool");}
public:
 using AsyncEnvPool<BenchEnv>::AsyncEnvPool;
 std::vector<int> ModelIds() const {Ready();std::vector<int> out;for(auto& env:envs_) out.push_back(env->ModelId());return out;}
 void SetModels(const std::vector<int>& ids,const std::vector<int>& models) {
  Ready();if(ids.size()!=models.size()) throw std::runtime_error("Model slot count differs");
  std::vector<bool> seen(envs_.size(),false);
  for(size_t i=0;i<ids.size();++i) {
    if(ids[i]<0 || size_t(ids[i])>=envs_.size() || seen[ids[i]]) throw std::runtime_error("Model slot invalid/duplicate");
    seen[ids[i]]=true;
    if(models[i]<0 || size_t(models[i])>=spec.config["model_files"_].size()) throw std::runtime_error("Model index out of range");
  }
  std::vector<BenchEnv::Prepared> prepared;
  for(size_t i=0;i<ids.size();++i) prepared.push_back(envs_[ids[i]]->PrepareModel(models[i]));
  for(size_t i=0;i<ids.size();++i) envs_[ids[i]]->Commit(std::move(prepared[i]));
 }
 std::vector<om::State> Observe() {Ready();std::vector<om::State> out;for(auto& env:envs_) out.push_back(env->Observe());return out;}
 std::vector<Vec> Snapshot() const {Ready();std::vector<Vec> out;for(auto& env:envs_) out.push_back(env->Snapshot());return out;}
 void RestoreModels(const std::vector<int>& models,const std::vector<Vec>& values) {
  Ready();if(models.size()!=envs_.size() || values.size()!=envs_.size()) throw std::runtime_error("Snapshot model/slot count differs");
  std::vector<BenchEnv::Prepared> prepared;
  for(size_t i=0;i<values.size();++i) prepared.push_back(envs_[i]->PrepareRestore(models[i],values[i]));
  for(size_t i=0;i<values.size();++i) envs_[i]->Commit(std::move(prepared[i]));
 }
 void Restore(const std::vector<Vec>& values) {
  Ready();if(values.size()!=envs_.size()) throw std::runtime_error("Snapshot slot count differs");
  RestoreModels(ModelIds(),values);
 }
};
}
using BenchEnvSpec=PyEnvSpec<om::BenchSpec>;
using BenchEnvPool=PyEnvPool<om::BenchPool>;
PYBIND11_MODULE(vsg_bench_envpool,m) {
 REGISTER(m,BenchEnvSpec,BenchEnvPool)
 py::reinterpret_borrow<py::class_<BenchEnvPool>>(m.attr("_BenchEnvPool"))
   .def("_restore_models",&BenchEnvPool::RestoreModels)
   .def("_model_ids",&BenchEnvPool::ModelIds).def("_set_models",&BenchEnvPool::SetModels)
   .def("_snapshot",&BenchEnvPool::Snapshot).def("_restore",&BenchEnvPool::Restore)
   .def("_observe",[](BenchEnvPool& pool) {
     auto states=pool.Observe();py::dict result;
     auto vectors=[&](const char* name,auto member) {
       py::array_t<double> values(std::vector<py::ssize_t>{py::ssize_t(states.size()),py::ssize_t([&](){size_t width=0;for(auto& state:states) width=std::max(width,(state.*member).size());return width;}())});
       double* out=values.mutable_data();
       size_t width=values.shape(1);
       for(auto& state:states) {auto& v=state.*member;std::fill(out,out+width,0.);std::copy(v.begin(),v.end(),out);out+=width;}
       result[name]=values;
     };
     vectors("frequency",&om::State::frequency);vectors("theta",&om::State::theta);
     vectors("power",&om::State::power);vectors("voltage",&om::State::voltage);
     vectors("mechanical_power",&om::State::mechanical_power);
     vectors("wind_state",&om::State::wind_state);vectors("wind_power",&om::State::wind_power);
     vectors("wind_reactive",&om::State::wind_reactive);vectors("wind_frequency",&om::State::wind_frequency);
     vectors("wind_current_rms",&om::State::wind_current_rms);vectors("wind_current_peak",&om::State::wind_current_peak);
     vectors("x",&om::State::x);vectors("actual_open",&om::State::actual_open);
     vectors("operating",&om::State::operating);vectors("stage_actual",&om::State::stage_actual);
     auto scalars=[&](const char* name,auto member) {
       py::array_t<double> values(states.size());auto* out=values.mutable_data();
       for(size_t i=0;i<states.size();++i) out[i]=states[i].*member;
       result[name]=values;
     };
     scalars("time",&om::State::time);scalars("first_slip",&om::State::first_slip);
     scalars("max_slip",&om::State::max_slip);scalars("mask",&om::State::mask);
     py::array_t<int> ids(states.size());py::array_t<bool> errors(states.size());
     for(size_t i=0;i<states.size();++i) {ids.mutable_data()[i]=i;errors.mutable_data()[i]=false;}
     result["model_id"]=py::cast(pool.ModelIds());
     result["env_id"]=ids;result["solver_error"]=errors;
     return result;
   });
}
