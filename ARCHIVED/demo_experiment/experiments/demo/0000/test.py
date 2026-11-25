"""
测试脚本：快速验证实验配置和入口点是否正常工作

使用方式：
    uv run python test.py

测试内容：
1. 验证实验配置是否正确加载
2. 验证 Entrypoint 是否能正确初始化
3. 验证配置转换是否正确
4. 可选：运行一个非常短的训练步骤（用于快速验证）
"""

import sys
from pathlib import Path

# 添加当前目录到路径，以便导入 configClass
sys.path.insert(0, str(Path(__file__).parent))

from .config_class.exp_config import experiment
from .Entrypoint import ExperimentEntrypoint


def test_config_loading():
    """测试配置加载"""
    print("=" * 60)
    print("测试 1: 配置加载")
    print("=" * 60)

    try:
        # 检查 experiment 配置
        assert experiment is not None, "experiment 配置未定义"
        assert experiment.env_id is not None, "env_id 未设置"
        assert experiment.env_cfg is not None, "env_cfg 未设置"
        assert experiment.algo_id is not None, "algo_id 未设置"
        assert experiment.algo_cfg is not None, "algo_cfg 未设置"

        print(f"✓ 环境 ID: {experiment.env_id.harl_name}")
        print(f"✓ 算法 ID: {experiment.algo_id.harl_name}")
        print(f"✓ 环境配置类型: {type(experiment.env_cfg).__name__}")
        print(f"✓ 算法配置类型: {type(experiment.algo_cfg).__name__}")

        # 检查 playbook 配置
        if experiment.env_cfg.playbook_specs:
            print(f"✓ Playbook 数量: {len(experiment.env_cfg.playbook_specs)}")
            for i, pb_spec in enumerate(experiment.env_cfg.playbook_specs):
                print(f"  - Playbook {i + 1}: {pb_spec.name}")

        # 检查 metric 配置
        if experiment.env_cfg.metric_cfgs:
            print(f"✓ Metric 数量: {len(experiment.env_cfg.metric_cfgs)}")
            for i, metric in enumerate(experiment.env_cfg.metric_cfgs):
                print(f"  - Metric {i + 1}: {metric.name}")

        print("✓ 配置加载测试通过\n")
        return True
    except Exception as e:
        print(f"✗ 配置加载测试失败: {e}\n")
        import traceback

        traceback.print_exc()
        return False


def test_entrypoint_initialization():
    """测试 Entrypoint 初始化"""
    print("=" * 60)
    print("测试 2: Entrypoint 初始化")
    print("=" * 60)

    try:
        ep = ExperimentEntrypoint()
        assert ep.experiment is not None, "Entrypoint 的 experiment 未设置"
        assert ep.experiment == experiment, "Entrypoint 的 experiment 与导入的不一致"

        print("✓ Entrypoint 初始化成功")
        print("✓ Experiment 配置已正确传递\n")
        return True
    except Exception as e:
        print(f"✗ Entrypoint 初始化失败: {e}\n")
        import traceback

        traceback.print_exc()
        return False


def test_config_conversion():
    """测试配置转换"""
    print("=" * 60)
    print("测试 3: 配置转换")
    print("=" * 60)

    try:
        ep = ExperimentEntrypoint()

        # 测试转换为 HARL 配置格式
        harl_cfg = ep._to_harl_config(mode="train", exp_name="test")

        # 检查返回的配置结构
        assert "args" in harl_cfg, "缺少 args 字段"
        assert "algo_args" in harl_cfg, "缺少 algo_args 字段"
        assert "env_args" in harl_cfg, "缺少 env_args 字段"

        # 检查 args 内容
        args = harl_cfg["args"]
        assert "env" in args, "args 中缺少 env 字段"
        assert "algo" in args, "args 中缺少 algo 字段"
        assert "exp_name" in args, "args 中缺少 exp_name 字段"

        print(f"✓ args.env: {args['env']}")
        print(f"✓ args.algo: {args['algo']}")
        print(f"✓ args.exp_name: {args['exp_name']}")

        # 检查 env_args 中是否包含 MMARL 相关信息
        env_args = harl_cfg["env_args"]
        if experiment.env_id.interface_factory is not None:
            assert "_use_mmarl_env" in env_args, "env_args 中缺少 _use_mmarl_env 标志"
            assert env_args["_use_mmarl_env"] == True, "_use_mmarl_env 标志应为 True"
            assert "_mmarl_env_id" in env_args, "env_args 中缺少 _mmarl_env_id"
            assert "_mmarl_env_cfg" in env_args, "env_args 中缺少 _mmarl_env_cfg"
            print("✓ MMARL 环境标志已正确设置")

        print("✓ 配置转换测试通过\n")
        return True
    except Exception as e:
        print(f"✗ 配置转换测试失败: {e}\n")
        import traceback

        traceback.print_exc()
        return False


def test_runner_initialization(dry_run=True):
    """测试 Runner 初始化（可选，dry_run=True 时只检查配置，不实际创建 runner）"""
    print("=" * 60)
    print("测试 4: Runner 初始化（配置检查）")
    print("=" * 60)

    if dry_run:
        print("⚠ 跳过实际 Runner 初始化（dry_run=True）")
        print(
            "  如需完整测试，请设置 dry_run=False（注意：这会实际创建 runner 和环境）\n"
        )
        return True

    try:
        ep = ExperimentEntrypoint()

        # 设置 results 目录
        results_dir = ep._setup_results_dir()
        print(f"✓ Results 目录: {results_dir}")

        # 尝试构建 runner（这会实际创建 runner 和环境，可能较慢）
        print("⚠ 正在构建 Runner（这可能需要一些时间）...")
        runner = ep._build_runner(mode="train", exp_name="test")

        assert runner is not None, "Runner 未成功创建"
        print("✓ Runner 初始化成功\n")
        return True
    except Exception as e:
        print(f"✗ Runner 初始化失败: {e}\n")
        import traceback

        traceback.print_exc()
        return False


def main():
    """主测试函数"""
    print("\n" + "=" * 60)
    print("MMARL 实验配置测试")
    print("=" * 60 + "\n")

    results = []

    # 运行所有测试
    results.append(("配置加载", test_config_loading()))
    results.append(("Entrypoint 初始化", test_entrypoint_initialization()))
    results.append(("配置转换", test_config_conversion()))
    results.append(
        ("Runner 初始化（配置检查）", test_runner_initialization(dry_run=True))
    )

    # 汇总结果
    print("=" * 60)
    print("测试结果汇总")
    print("=" * 60)

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for name, result in results:
        status = "✓ 通过" if result else "✗ 失败"
        print(f"{name}: {status}")

    print(f"\n总计: {passed}/{total} 测试通过")

    if passed == total:
        print("\n🎉 所有测试通过！实验配置正确。")
        print("\n下一步：")
        print("  - 运行完整训练: uv run python Entrypoint.py --mode train")
        print("  - 运行评估: uv run python Entrypoint.py --mode eval")
        print("  - 运行渲染: uv run python Entrypoint.py --mode render")
        return 0
    else:
        print("\n❌ 部分测试失败，请检查配置。")
        return 1


if __name__ == "__main__":
    sys.exit(main())
