"""
验证 Baseline 配置正确性

验证：
1. Baseline 配置成功关闭扩展观测和暂态奖励
2. Baseline 仍然保留课程学习 Playbook
3. 配置可以正确转换为 ExperimentConfig
"""

from mmarl_custom.customized_envs.sumo_multi_scale.exp_config import (
    SumoMultiScaleEnvConfig,
    SumoSceneScale,
    SumoMultiScaleConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode


def test_baseline_config():
    """测试 Baseline 配置关闭扩展功能"""
    print("=" * 80)
    print("测试 1: Baseline 配置关闭扩展功能")
    print("=" * 80)

    for scale in SumoSceneScale:
        print(f"\n{scale.value} Baseline 配置：")

        # 创建 Baseline 配置
        baseline_cfg = SumoMultiScaleEnvConfig(
            scale=scale,
            extended_obs_enabled=False,
            transient_reward_enabled=False,
        )

        # 验证开关已关闭
        assert (
            not baseline_cfg.extended_obs_enabled
        ), f"{scale.value}: extended_obs should be disabled"
        assert (
            not baseline_cfg.transient_reward_enabled
        ), f"{scale.value}: transient_reward should be disabled"
        print(f"  ✓ 扩展观测: {baseline_cfg.extended_obs_enabled}")
        print(f"  ✓ 暂态奖励: {baseline_cfg.transient_reward_enabled}")

        # 验证仍然有 Playbook（课程学习保留）
        assert (
            len(baseline_cfg.playbook_specs) > 0
        ), f"{scale.value}: Playbook should be present"
        print(f"  ✓ Playbook: {len(baseline_cfg.playbook_specs)} 个")

        # 验证 Playbook 参数
        playbook_spec = baseline_cfg.playbook_specs[0]
        params = playbook_spec.params
        print(f"  ✓ 课程学习阶段数: {len(params.stages)}")

    print("\n✓ 所有 Baseline 配置正确关闭扩展功能")


def test_baseline_vs_main():
    """测试 Baseline 与主实验的差异"""
    print("\n" + "=" * 80)
    print("测试 2: Baseline 与主实验配置对比")
    print("=" * 80)

    for scale in SumoSceneScale:
        print(f"\n{scale.value} 场景对比：")

        # 主实验配置
        main_cfg = SumoMultiScaleEnvConfig(
            scale=scale,
            extended_obs_enabled=True,
            transient_reward_enabled=True,
        )

        # Baseline 配置
        baseline_cfg = SumoMultiScaleEnvConfig(
            scale=scale,
            extended_obs_enabled=False,
            transient_reward_enabled=False,
        )

        # 验证差异
        assert (
            main_cfg.extended_obs_enabled != baseline_cfg.extended_obs_enabled
        ), "extended_obs 应该不同"
        assert (
            main_cfg.transient_reward_enabled != baseline_cfg.transient_reward_enabled
        ), "transient_reward 应该不同"

        # 验证相同
        assert main_cfg.scale == baseline_cfg.scale, "scale 应该相同"
        assert main_cfg.reward_fn == baseline_cfg.reward_fn, "reward_fn 应该相同"
        assert main_cfg.delta_time == baseline_cfg.delta_time, "delta_time 应该相同"
        assert (
            len(main_cfg.playbook_specs) == len(baseline_cfg.playbook_specs)
        ), "Playbook 数量应该相同"

        print(f"  ✓ 扩展观测: 主实验={main_cfg.extended_obs_enabled}, Baseline={baseline_cfg.extended_obs_enabled}")
        print(f"  ✓ 暂态奖励: 主实验={main_cfg.transient_reward_enabled}, Baseline={baseline_cfg.transient_reward_enabled}")
        print(f"  ✓ 场景规模: 主实验={main_cfg.scale.value}, Baseline={baseline_cfg.scale.value}")
        print(f"  ✓ Playbook: 主实验={len(main_cfg.playbook_specs)}, Baseline={len(baseline_cfg.playbook_specs)}")

    print("\n✓ Baseline 与主实验配置差异正确")


def test_experiment_config_conversion():
    """测试配置转换为 ExperimentConfig"""
    print("\n" + "=" * 80)
    print("测试 3: Baseline 配置转换为 ExperimentConfig")
    print("=" * 80)

    for scale in SumoSceneScale:
        print(f"\n{scale.value} Baseline：")

        # 创建 Hydra 配置
        hydra_cfg = SumoMultiScaleConfig()
        hydra_cfg.mode = RunMode.TRAIN
        hydra_cfg.env_cfg = SumoMultiScaleEnvConfig(
            scale=scale,
            extended_obs_enabled=False,
            transient_reward_enabled=False,
        )

        # 转换为 ExperimentConfig
        exp_cfg = hydra_cfg.to_experiment()

        # 验证转换成功
        assert exp_cfg.env_cfg.scale == scale, "scale 未正确传递"
        assert not exp_cfg.env_cfg.extended_obs_enabled, "extended_obs 应该关闭"
        assert not exp_cfg.env_cfg.transient_reward_enabled, "transient_reward 应该关闭"

        print(f"  ✓ 转换成功，scale = {exp_cfg.env_cfg.scale.value}")
        print(f"  ✓ extended_obs_enabled = {exp_cfg.env_cfg.extended_obs_enabled}")
        print(f"  ✓ transient_reward_enabled = {exp_cfg.env_cfg.transient_reward_enabled}")
        print(f"  ✓ env_id = {exp_cfg.env_id}")
        print(f"  ✓ algo_id = {exp_cfg.algo_id}")

    print("\n✓ 所有 Baseline 配置转换正确")


def test_env_args_propagation():
    """测试配置开关正确传递到 env_args"""
    print("\n" + "=" * 80)
    print("测试 4: 配置开关传递到 env_args")
    print("=" * 80)

    scale = SumoSceneScale.SMALL_2x2

    # Baseline 配置
    baseline_cfg = SumoMultiScaleEnvConfig(
        scale=scale,
        extended_obs_enabled=False,
        transient_reward_enabled=False,
    )

    # 转换为 env_args
    env_args = baseline_cfg.to_harl_env_args()

    # 验证 _mmarl_transient 配置
    assert "_mmarl_transient" in env_args, "_mmarl_transient 应该存在"
    transient_cfg = env_args["_mmarl_transient"]

    assert not transient_cfg["reward_enabled"], "reward_enabled 应该为 False"
    assert not transient_cfg["extended_obs_enabled"], "extended_obs_enabled 应该为 False"

    print("\n✓ env_args['_mmarl_transient']:")
    print(f"  ✓ reward_enabled = {transient_cfg['reward_enabled']}")
    print(f"  ✓ extended_obs_enabled = {transient_cfg['extended_obs_enabled']}")
    print(f"  ✓ detector_config 存在: {transient_cfg.get('detector_config') is not None}")
    print(f"  ✓ reward_config 存在: {transient_cfg.get('reward_config') is not None}")

    print("\n✓ 配置开关正确传递到 env_args")


def main():
    """运行所有测试"""
    print("\n" + "🧪 " * 40)
    print("SUMO Multi-Scale Baseline 配置验证")
    print("🧪 " * 40)

    try:
        test_baseline_config()
        test_baseline_vs_main()
        test_experiment_config_conversion()
        test_env_args_propagation()

        print("\n" + "=" * 80)
        print("✅ 所有测试通过！")
        print("=" * 80)
        print("\nBaseline 配置验证成功！")
        print("\n下一步：")
        print("  1. 启动训练: cd sources/new_arch/runs/260118 && ./run.sh start")
        print("  2. 查看状态: ./run.sh status")
        print("  3. 查看日志: tail -f logs/sumo_2x2_baseline.log")

    except AssertionError as e:
        print(f"\n❌ 测试失败: {e}")
        raise
    except Exception as e:
        print(f"\n❌ 发生错误: {e}")
        import traceback

        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
