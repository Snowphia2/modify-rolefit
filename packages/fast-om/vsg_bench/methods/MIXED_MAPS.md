# 混合地图构件与准备状态

　　混合网区分电气网络、设备方程、运行点和控制槽位。当前完成简化SG构件、39-K5潮流/RLC、独立Python参考及C++ EnvPool耦合。采用声明限值初态的GRID39-K5已进入ScenarioSpec及批量训练入口，45秒整套资格与正式效果比较仍待完成，详见[混合网地图](../maps/GRID39-K5.md)。现有全VSG39的成绩不构成混合网结果。

## 简化SG

　　synchronous_machine.py实现经典转子与一阶机械功率调速器，状态为未折返相角、角频率偏移及机械功率。电气功率是待接入网络的输入；机械功率依据频率偏移跟踪下垂给定，并受上下限约束。转子速度阻尼与调速器下垂反馈分别计算，避免重复计算同一频率反馈。内部EMF固定，没有励磁、PSS或磁链衰减。SG角色为非RL控制设备，其机械动态无法由VSG的即时D参数代替。

　　独立线性矩阵指数、限值和稳态平衡共2项检查通过。500MVA、H4秒、下垂5%、调速时间常数0.4秒、阻尼1pu、机械功率0–800MW的组件完成独立Modelica5秒对照。初态500MW，在1秒增加100MW电气需求；最大频差3.002e-9Hz、相角6.811e-9rad、机械功率0.43586W，门槛通过。该结果属于独立构件，尚未验证电气网络反馈。

```bash
OPENBLAS_NUM_THREADS=1 .venv-marl/bin/python -m vsg_bench.tools.verify_sg \
  --output NEW_COMPONENT_OUTPUT
```

## 39-K5电气准备

　　mixed39.py以固定版本MATPOWER39为底图，原10台SG在30–39母线，新增5台VSG在4/12/18/21/26母线，15个源监控槽、5个VSG控制槽，357个三相电气坐标。该底图与原SLX追踪的GRID39-A10独立登记。负荷按原运行电压转换为恒阻抗，负无功需求使用电容，网络电气初始化残差8.533e-14pu。

　　每台新增VSG30MVA、15MW，H2秒、下垂5%。电压设点保持原未增设VSG时的潮流母线电压，初始视在功率16.11/15.10/15.00/15.00/15.11MVA。原1pu设点准备出现74.31/19.03/108.85/180.75/276.43MVA，超容量的v2产物保留并登记不可用于运行期。

　　SG控制器基准为1000MVA、H4秒、下垂5%、调速时间常数0.4秒、速度阻尼1pu、机械功率0–1500MW，属于补充bench假设。第10台SG初始视在功率超过1000MVA控制器基准，物理设备额定容量及Q/热限值仍待核验，report明确sg_physical_apparent_rating_verified=false。控制器基准不构成物理额定容量的验收证据。

```bash
OPENBLAS_NUM_THREADS=1 .venv-marl/bin/python -m vsg_bench.mixed39 \
  --output NEW_MAP_PREPARATION_OUTPUT
```

　　mixed39_k5_electrical_preparation_v4保存运行点、完整稀疏E/K/B数组、控制/SG槽位、源码摘要及源码副本。角色、初始电气残差、功率测量和新增VSG容量检查通过。后续资格仍包括SG物理容量、长时段及更多电气事件的独立参考。风场与Kundur等其余混合地图继续建设。

## 独立耦合原型

　　mixed39_plant.py实际耦合完整RLC网络、SG机械调速状态及VSG转子。5个物理M/D动作仅控制VSG，10台SG为独立机械动态，全部15台源参与电气/相角监控。只投影E=0代数坐标，保存所有电容/电感储能坐标。

　　native_mixed39.py提供同参数的独立Modelica参考。0.3秒无扰动及100MW增载均通过频率与相角门槛；增载最大频差1.209e-6Hz，相角2.374e-5度，SG机械功率变化2.455MW，机械功率误差33.995W。电气功率差28.77kW单独记录，完整电气门槛、长时段和SG容量尚待验收。

```bash
OPENBLAS_NUM_THREADS=1 .venv-marl/bin/python -m vsg_bench.native_mixed39 \
  --load-mw 100 --event-s .05 --end-s .3 --output NEW_COUPLED_REFERENCE_OUTPUT
```

## C++ EnvPool混合源原型

　　envpool_models_mixed39.py导出专用kind34模型。envpool_native中的SparsePlant保存10个SG机械功率状态，按调速器方程推进；5个VSG动作槽与SG监测槽分离。零储能投影保留全部电感和电容状态，快照保存机械状态、事件阶段与求解器缓存。模型角色覆盖、SG/VSG槽位互斥、机械功率上下限和SG动作禁止在C++入口校验。

　　envpool_mixed39.NativeMixed39Prototype通过真实AsyncEnvPool执行积分，没有Python积分回退。两个实例、两个线程、随机VSG参数下，100MW负荷脉冲、VSG退出及短路轨迹与独立Python参考一致，中途恢复后所有监测量逐项相同。损坏第二实例机械功率的恢复请求被拒绝，两个实例原状态保持。初版三项专项检查通过，后续构造校验版本的完整回归另见IMPLEMENTATION_STATUS。

　　mixed39_envpool_load_native_alignment_v1保存真实C++与独立Modelica的100MW增载对照。最大频差1.209e-6Hz、相角2.374e-5度，满足已声明的两项门槛；电气功率差28.77kW、机械功率差33.995W单独记录。该证据限于登记固定参数与短时增载，尚未覆盖任意学习动作的原生资格、长时段及所有电气门槛。

```bash
OPENBLAS_NUM_THREADS=1 .venv-marl/bin/python -m vsg_bench.tools.verify_native_mixed39 \
  EXISTING_INDEPENDENT_REFERENCE --output NEW_ENVPOOL_COMPARISON_OUTPUT
```

　　Modelica参考也接受显式EventSpec数组，支持多节点load_z脉冲和SG/VSG的source_power阶跃或脉冲。SG功率命令进入有时间常数的机械调速目标，VSG命令进入转子功率给定。现已新增线路/源退出及短路的独立Modelica参考；0.5秒组合的全源转子门槛失败，运行源25μs对照门槛通过，完整资格仍待完成，具体证据见IMPLEMENTATION_STATUS。

## 声明设备限值的候选初态

　　原准备运行点存在两项原数据限值违反：37母线SG无功约−2.129Mvar，低于0Mvar下限；36母线电压设点1.0636pu，高于1.06pu上限。operating_limits.py按原P/Q、母线电压及支路rateA审计。机组mBase用于控制器基准，未据此推定视在额定容量。未登记rateA的支路会单列，初态检查不构成完整动态能力验证。

　　declared_limits_prepared采用明确的初态规则：电压源设点限制在原母线范围内；超过无功限值的PV源转为固定界值Q的PQ源，再求潮流。该候选在36母线使用1.06pu，在37母线使用0Mvar。mixed39_limited_initial_candidate_v1保存新表、潮流及变更记录，全部已声明初态限值与新增VSG容量检查通过。该规则没有最优调度或励磁控制的含义。

　　Mixed39Circuit、Mixed39Plant和NativeMixed39Prototype显式接受initialization参数，默认仍为unconstrained_declared。新候选为GRID39-K5_LIMITED_PREPARATION，其模型文件及快照合同独立。可执行ScenarioSpec登记GRID39-K5，并要求declared_limits_prepared；历史无约束初态仅通过独立原型访问。独立Modelica参考也登记同一初始化，EnvPool对照从参考登记中读取该值，避免用不同运行点比较。SG视在容量、完整能力曲线及新候选长时段资格仍需独立处理。

```bash
OPENBLAS_NUM_THREADS=1 .venv-marl/bin/python -m vsg_bench.tools.prepare_mixed39_limits \
  --output NEW_LIMITED_POINT_OUTPUT
OPENBLAS_NUM_THREADS=1 .venv-marl/bin/python -m vsg_bench.native_mixed39 \
  --initialization declared_limits_prepared --load-mw 300 --event-s 2 --end-s 10 \
  --output NEW_LIMITED_DYNAMIC_REFERENCE_OUTPUT
```
