# 整套场景数值资格

　　当前整套精度阶梯的快速候选统一使用EnvPool，包括33、118、原39、混合39、IEEE9与参数化弱网。case_manifest记录fast_electrical_backend，冻结副本保留私有扩展与源码摘要。历史版本中33/118的Python参考资格和后续EnvPool迁移对拍仍保留原范围，新版本不据此修改旧产物。

　　118原生参考现输出母线电压、源电流代理和实际故障活动状态，统一安全评分与终止裁剪可以消费这些信号。118及33的物理源码合同同时覆盖EnvPool适配、矩阵导出和C++实现。固定控制资格仍不代表任意学习参数轨迹的精度资格。

　　当前118全部54个45秒工况的EnvPool资格组为118_complete_envpool_numerical_qualification_v1，21训练/12验证/21测试，8个独立worker；当前未完成。新版0.1秒负荷脉冲的IDA参考及严格消费通过；修正后的FMI导出和真实闭环也通过同场景门槛，但FMI墙钟105.809秒，不能据短时闭环扩大为长时原生学习资格或与EnvPool训练吞吐混用。

　　qualify.py 为登记 Suite 的每个场景生成固定控制器原生参考，然后按100μs、25μs精度阶梯核验快速后端。频率、相对相角、实际触点时刻和物理结果使用已有 validate.compare 阈值。失败尝试保留，只有全部场景通过的 Suite 才生成 qualified_suite.json。

　　资格任务在输出目录冻结完整运行代码，子进程从该快照执行。原生、各精度尝试及 gate 均进入文件摘要台账。原生错误、积分错误和结果篡改进入 invalid，不能转换为物理失稳或有效资格。load_qualified_suites 核验源码快照、物理及评分代码、场景身份、控制器、数值阈值、台账和发布场景。

```bash
.venv-marl/bin/python -m vsg_bench.qualify \
  vsg_bench/configs/catalog33_sync_v1/validation.json \
  --workers 2 --ladder .0001 .000025 --output NEW_OUTPUT_DIR
```

　　实际产物33_sync_validation_numerical_qualification_v1包含5个45秒验证场景。5项均通过，其中故障场景case_2使用25μs，其余使用100μs。发布套件及所有原生参考、失败精度尝试保留。资格范围为登记的固定M/D控制器、决策采样频率和相角、触点及结果。它没有覆盖任意学习动作轨迹、电磁瞬态未采样电流峰值、训练/测试全套场景，也没有自动授予新增EnvPool后端数值资格。EnvPool仍需独立与已核验参照对拍。

## 主实验登记

　　ExperimentPlan的numerical_qualifications为资格产物目录列表。登记时核验每个目录的实际证据，并要求三种split、完整场景身份和积分精度精确覆盖实验清单。实验报告fixed_controller_numerical_evidence保存证据范围与摘要。该字段只证明登记固定控制器；学习策略动作轨迹仍需独立验证。

　　新增EnvPool后端使用以下流程消费通过资格的场景：

```bash
.venv-marl/bin/python -m vsg_bench.tools.align_qualified_envpool \
  outputs/vsg_bench/33_sync_validation_numerical_qualification_v1 \
  --threads 2 --output NEW_ALIGNMENT_DIR
```

　　流程核验资格，建立已通过参照的只读链接，运行完整EnvPool轨迹，然后检查频率、相角、电压、电流、功率、实际开断时刻和机组掩码。失败、无效与中断记录保留，--resume复用有完整摘要的阶段。

## 实际学习控制序列重放

　　native_replay33.py读取冻结评价signals.npz的parameter_time、applied_parameters和control_source_indices。控制时刻须从零开始，与决策时钟一致；每个时间区间使用该区间实际施加的M/D。独立Modelica参考使用CombiTimeTable的ConstantSegments及末值保持，固定频率外部电源保留原参数，退出机组沿用原模型的baseline及零功率规则。

```bash
.venv-marl/bin/python -m vsg_bench.native_replay33 \
  FROZEN_EVALUATION_DIR --output NEW_NATIVE_REPLAY_DIR
```

　　实际完成MAPPO、Kang PPO及Yang SAC三个冻结控制序列的0.2秒负荷/短路/退出组合重放。输入来自24联合步的执行检查权重，积分25μs；OpenModelica IDA/KLU采用100μs最大步长。三者频率、相对相角、实际触点及物理结果均通过现有数值gate。径向地图输出33_frozen_recorded_control_replay_v1及33_frozen_recorded_independent_replay_v1。

　　记录序列重放验证一个给定输入下的电气积分一致性。参考模型内没有运行策略，因此尚未证明策略在IDA反馈观测下得到相同动作，也没有证明任意控制序列、45秒完整学习轨迹或电磁电流峰值的数值正确性。原始输入摘要、生成的Modelica模型、编译/运行日志、CSV、NPZ及gate全部保留。
## 严格复用独立原生参考

　　tools.import_native_reference可将已有独立Modelica CSV按当前右极限采样和评分规则导入新目录。该入口核对完整场景、固定控制器、当前生成方程文本与原模型逐字相同、成功完成日志及完整期限。原CSV、日志、编译日志与模型的摘要保留在reference_import.json；原目录只读。导入产物明确未重新执行Modelica，也不因此获得快速后端资格。

```bash
OPENBLAS_NUM_THREADS=1 .venv-marl/bin/python -m vsg_bench.qualify \
  --case-worker REGISTERED_SCENARIO.json --native-reference EXISTING_NATIVE_REFERENCE \
  --ladder .0000125 --output NEW_CASE_QUALIFICATION_OUTPUT
```

　　native-reference目前用于明确的case worker。它只节省方程完全相同的原生参考执行，EnvPool仍按新精度真实推进，随后通过既有频率、相角、触点及恢复标签门槛。场景、控制器或方程源码不同会在生成输出前拒绝。单工况通过不能替代完整suite发布；既有源码或扩展改变后，严格资格消费仍按当前身份核验。

　　整套协调器也支持重复指定native-reference-group。协调器核验上游完整case台账与每个原生输入摘要，要求覆盖所有精确场景并排除重复来源。当前冻结worker仍逐一校验生成方程文本、导入原CSV、真实推进EnvPool并计算精度gate。参考组中某次快速精度失败不会使独立原生CSV自动无效，也不会自动获得新的快速资格；新精度证据保存在新输出组。

```bash
OPENBLAS_NUM_THREADS=1 .venv-marl/bin/python -m vsg_bench.qualify \
  CURRENT_TRAIN_SUITE.json CURRENT_VALIDATION_SUITE.json CURRENT_TEST_SUITE.json \
  --native-reference-group EXISTING_QUALIFICATION_GROUP \
  --ladder .0001 .000025 .0000125 --workers 2 --output NEW_QUALIFICATION_GROUP
```

　　resume-manifest从登记文件恢复相同参考组及精度阶梯，不能用resume替换原记录。原上游台账损坏、来源歧义、控制器不同或覆盖缺失均拒绝发布。新产物保留原生参考来源、当前采样/评分源与扩展摘要，因此版本检查继续适用。

## 跨地图原生参考精确复用

　　`tools/import_native_reference.py`现在支持33、原39与118，原有混合网路径保留。复用前逐字核对当前生成Network.mo，并检查118的Components.mo、原39的Components.mo/Controls.mo；共同检查scenario、固定控制器、完整期限及原生成功日志。复制原CSV后用当前右极限采样/评分形成新证据，结果明确记录imported_original_independent_CSV，不宣称重新执行Modelica。资格注册摘要现在包含所有支撑Modelica文件，避免只登记Network.mo。

　　33/原39/118各一项真实参考导入已成功。原39首次多线程BLAS生成的潮流初态末位差异导致精确方程拒绝；统一至原任务单线程BLAS后逐字匹配，未放宽比较。方程变化及118支撑组件变化拒绝测试、资格编排与采样专项共13项通过，用时2.18秒。33/118原生采样评分抽为共享函数，原生运行与导入复用同一实现。

　　`33_tie_sync_imported_numerical_qualification_v3`与`original39_imported_numerical_qualification_v3`已启动当前源码各25场景资格，复用只读独立原生证据，重新执行EnvPool100/25/12.5μs精度阶梯，不沿用旧快速后端通过标签。当前整套仍在运行；旧118资格主进程继续执行其冻结版本，完成后再判断参考可复用性。整体goal保持active。
