"""
═══════════════════════════════════════════════════════════════════
Evaluation V2 - 基于 Python Config
═══════════════════════════════════════════════════════════════════
使用新的evaluation框架和Python配置系统。

使用方式：
    # 使用 runs 配置
    uv run python eval_v2_new.py --run runs.eval.mw_baseline

    # 使用模板配置
    uv run python eval_v2_new.py --template quick_test
    uv run python eval_v2_new.py --template full_eval

架构优势：
- 类型安全：Python dataclass + 类型注解
- 高内聚低耦合：环境配置在环境文件夹
- 零侵入：configs是框架库，runs是用户空间
- 单一数据源：scenario_presets消除重复定义
"""

import wandb
from eval_framework.environments.multiwalker.configs.scenario_presets import (
    ScenarioPreset,
)
import sys
import argparse
from typing import Any
import importlib


# 导入框架
from eval_framework.core import EvalRunner
from eval_framework.environments.multiwalker import MultiWalkerEnvironment
from configs.root_config import RootConfig


# ════════════════════════════════════════════════════════════════
# 工具函数
# ════════════════════════════════════════════════════════════════


def print_banner(title: str) -> None:
    """打印标题横幅"""
    print("\n" + "═" * 70)
    print(title)
    print("═" * 70)


def load_config_from_run(run_path: str) -> RootConfig:
    """
    从 runs 文件夹加载配置

    Args:
        run_path: 运行配置路径，如 "runs.eval.mw_baseline"

    Returns:
        RootConfig 对象
    """
    try:
        module = importlib.import_module(run_path)
        if not hasattr(module, "get_config"):
            raise AttributeError(f"{run_path} 没有 get_config() 函数")
        return module.get_config()
    except ImportError as e:
        print(f"错误：无法导入 {run_path}")
        print(f"详情：{e}")
        sys.exit(1)


def load_config_from_template(template_name: str) -> RootConfig:
    """
    从模板加载配置

    Args:
        template_name: 模板名称（quick_test/full_eval）

    Returns:
        RootConfig 对象
    """
    try:
        if template_name == "quick_test":
            from configs.templates.quick_test import get_quick_test_config

            return get_quick_test_config()
        elif template_name == "full_eval":
            from configs.templates.full_eval import get_full_eval_config

            return get_full_eval_config()
        else:
            print(f"错误：未知的模板名称 '{template_name}'")
            print("可用模板：quick_test, full_eval")
            sys.exit(1)
    except ImportError as e:
        print(f"错误：无法加载模板 {template_name}")
        print(f"详情：{e}")
        sys.exit(1)


def create_environment(env_name: str) -> Any:
    """
    根据环境名称创建Environment实例

    Args:
        env_name: 环境名称

    Returns:
        Environment实例
    """
    if env_name == "multiwalker":
        return MultiWalkerEnvironment()
    else:
        raise NotImplementedError(f"Environment '{env_name}' not yet implemented")


# ════════════════════════════════════════════════════════════════
# 主函数
# ════════════════════════════════════════════════════════════════


def main():
    """主函数"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="Evaluation V2 - Python Config Mode")
    parser.add_argument(
        "--run", type=str, help="运行配置路径，如 runs.eval.mw_baseline"
    )
    parser.add_argument(
        "--template", type=str, help="模板名称，如 quick_test 或 full_eval"
    )
    args = parser.parse_args()

    # 加载配置
    if args.run:
        print(f"从 runs 加载配置：{args.run}")
        config = load_config_from_run(args.run)
    elif args.template:
        print(f"从模板加载配置：{args.template}")
        config = load_config_from_template(args.template)
    else:
        print("错误：请指定 --run 或 --template")
        print("示例：")
        print("  python eval_v2_new.py --run runs.eval.mw_baseline")
        print("  python eval_v2_new.py --template quick_test")
        sys.exit(1)

    print_banner("Evaluation Framework V2 - Python Config Mode")

    # ════════════════════════════════════════════════════════════
    # 0. 打印配置
    # ════════════════════════════════════════════════════════════
    print("\n[配置信息]")
    print("配置类型: Python Structured Config (dataclass)")
    print(f"算法: {config.algorithm.name}")
    print(f"环境: {config.environment_name}")
    print(f"场景数: {len(config.scenarios)}")
    print(f"场景列表: {[s.name for s in config.scenarios]}")

    # ════════════════════════════════════════════════════════════
    # 1. 创建环境
    # ════════════════════════════════════════════════════════════
    print("\n[1/4] 创建环境...")
    environment = create_environment(config.environment_name)
    print(f"  ✓ 环境名称: {environment.env_name}")

    # ════════════════════════════════════════════════════════════
    # 2. 创建 EvalRunner
    # ════════════════════════════════════════════════════════════
    print("\n[2/4] 创建 EvalRunner...")
    runner = EvalRunner(environment=environment, root_config=config)
    print("  ✓ EvalRunner 创建完成")

    wandb.init(
        project="eval-v2", name=config.algorithm.name
    )  # FIXME: not done configuring

    # ════════════════════════════════════════════════════════════
    # 3. 执行评估 - 遍历所有场景
    # ════════════════════════════════════════════════════════════
    print("\n[3/4] 执行评估...")
    print(f"  ⚙  总场景数：{len(config.scenarios)}")

    # 存储所有场景的评估结果
    all_results = []

    try:
        # 获取评估配置
        from configs.tasks.eval_config import EvalTaskConfig

        if not isinstance(config.task, EvalTaskConfig):
            print("错误：任务配置不是 EvalTaskConfig 类型")
            sys.exit(1)

        eval_task_config = config.task

        # 遍历所有场景，逐个执行评估
        for idx, scenario_preset in enumerate[ScenarioPreset](config.scenarios, 1):
            print("\n  ────────────────────────────────────────")
            print(f"  [{idx}/{len(config.scenarios)}] 评估场景：{scenario_preset.name}")
            print("  ────────────────────────────────────────")

            # 将 ScenarioPreset 转换为 BaseScenario
            from eval_framework.environments.multiwalker.scenarios import (
                GenericScenario,
            )

            scenario = GenericScenario.from_preset(
                scenario_preset, num_episodes=eval_task_config.general.eval_episodes
            )

            # 执行单个场景的评估
            scenario_result = runner.run_scenario(scenario)

            # 添加算法和变体信息
            scenario_result["algo"] = config.algorithm.name
            scenario_result["variant"] = getattr(config.algorithm, "variant", "default")
            scenario_result["desc"] = (
                f"[{scenario_result['algo']}]<{scenario_result['variant']}>_{scenario_result['scenario']}"
            )

            # 收集结果
            all_results.append(scenario_result)

            print(f"  ✓ 场景 '{scenario.name}' 评估完成")
            print(f"    - 总时间：{scenario_result['total_time']:.2f}s")
            print(f"    - Episodes：{scenario_result['total_episodes']}")

    except Exception as e:
        print(f"\n  ✗ 评估失败：{e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)

    # ════════════════════════════════════════════════════════════
    # 4. 保存结果
    # ════════════════════════════════════════════════════════════
    print("\n[4/4] 保存结果...")

    import json
    import os
    from datetime import datetime

    # 创建保存目录
    now = datetime.now()
    mmdd = now.strftime("%m%d")
    hhmm = now.strftime("%H%M%S")
    save_dir = f"./results/eval_v2/{mmdd}/{hhmm}"
    os.makedirs(save_dir, exist_ok=True)

    # 保存每个场景的结果
    for result in all_results:
        # 处理 numpy 类型（如果有）
        import numpy as np

        def convert_np(obj):
            """递归转换 numpy 类型为 Python 原生类型"""
            if isinstance(obj, dict):
                return {k: convert_np(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_np(v) for v in obj]
            elif isinstance(obj, np.generic):
                return obj.item()
            else:
                return obj

        result_clean = convert_np(result)

        # 保存单个场景结果
        json_path = os.path.join(
            save_dir, f"{result_clean['algo']}_{result_clean['scenario']}.json"
        )
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(result_clean, f, ensure_ascii=False, indent=2)

        print(f"  ✓ 已保存：{json_path}")

    # 保存汇总结果
    summary_path = os.path.join(save_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"  ✓ 汇总结果：{summary_path}")

    # ════════════════════════════════════════════════════════════
    # 5. 总结
    # ════════════════════════════════════════════════════════════
    print_banner("评估完成！")

    # 打印评估统计
    print("\n📊 评估统计：")
    print(f"  • 总场景数：{len(all_results)}")
    print(f"  • 总耗时：{sum(r['total_time'] for r in all_results):.2f}s")
    print(
        f"  • 平均耗时：{sum(r['total_time'] for r in all_results) / len(all_results):.2f}s/场景"
    )

    # 打印每个场景的关键指标
    print("\n📈 场景结果概览：")
    for result in all_results:
        print(f"\n  【{result['scenario']}】")
        print(f"    算法：{result['algo']}")
        print(f"    Episodes：{result['total_episodes']}")
        print(f"    耗时：{result['total_time']:.2f}s")

        # 打印部分 metrics（如果有）
        if "metrics" in result and result["metrics"]:
            print(f"    Metrics：{list(result['metrics'].keys())}")

    print("\n架构优势：")
    print(
        f"  ✓ 高内聚：{config.environment_name}的所有配置在 eval_framework/environments/{config.environment_name}/configs/"
    )
    print("  ✓ 低耦合：configs 是稳定框架库，runs 是用户空间")
    print("  ✓ 零侵入：用户只需修改 runs/ 文件夹")
    print("  ✓ 类型安全：Python dataclass + 完整类型注解")
    print("  ✓ 单一数据源：scenario_presets 消除重复定义")

    print("\n使用示例：")
    print("  # 使用 runs 配置")
    print("  python eval_v2_new.py --run runs.eval.mw_baseline")
    print("  python eval_v2_new.py --run runs.eval.mw_stress_test")
    print("")
    print("  # 使用模板")
    print("  python eval_v2_new.py --template quick_test")
    print("  python eval_v2_new.py --template full_eval")

    print("\n自定义配置：")
    print("  1. 在 runs/eval/ 创建新的配置文件")
    print("  2. 定义 get_config() 函数返回 RootConfig")
    print("  3. 运行：python eval_v2_new.py --run runs.eval.your_config")

    print("\n" + "═" * 70)

    exit()


if __name__ == "__main__":
    main()
