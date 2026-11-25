#include "envpool/openmodelica/dense.h"
#include "envpool/openmodelica/fmu.h"
#include "envpool/openmodelica/sparse.h"
#include "envpool/openmodelica/task.h"
#include <chrono>
#include <iostream>
int main(int argc, char **argv) {
  try {
    if (argc < 5) {
      std::cerr << "参数: 模型文件 积分步长 决策步数 FMU目录\n";
      return 2;
    }
    auto plant =
        om::MakePlant(argv[1], std::stod(argv[2]), .01, 10., .7, 3., argv[4]);
    om::TaskConfig cfg;
    cfg.horizon = 30;
    cfg.survival = true;
    om::Task task(*plant, cfg);
    auto result = task.Reset();
    om::Vec action(2 * plant->ng, 0);
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < std::stoi(argv[3]); ++i) {
      result = task.Step(action);
      if (result.invalid)
        throw std::runtime_error("检测到数值异常");
      if (result.terminated || result.truncated)
        break;
    }
    auto seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    std::cout << "{\"steps\":" << result.count
              << ",\"simulation_time\":" << result.state.time
              << ",\"seconds\":" << seconds
              << ",\"frequency_spread_hz\":" << result.spread_hz
              << ",\"reason\":" << result.reason << "}\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
