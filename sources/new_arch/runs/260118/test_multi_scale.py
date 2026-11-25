"""
SUMO Multi-Scale 配置验证脚本

验证：
1. 场景规模枚举和注册表正确配置
2. 不同规模的场景参数自动适配
3. Playbook 阶段根据 lane_ids 数量动态调整
4. 配置可以正确转换为 ExperimentConfig
"""

from mmarl_custom.customized_envs.sumo_multi_scale.exp_config import (
    SumoSceneScale,
    SCALE_REGISTRY,
    SumoMultiScaleEnvConfig,
    SumoMultiScaleEvalEnvConfig,
)


def test_scale_registry():
    """测试场景配置注册表"""
    print("=" * 80)
    print("测试 1: 场景配置注册表")
    print("=" * 80)

    for scale in SumoSceneScale:
        cfg = SCALE_REGISTRY[scale]
        print(f"\n{scale.value} 场景配置：")
        print(f"  - 节点数: {cfg.num_agents}")
        print(f"  - net_file: {cfg.net_file}")
        print(f"  - route_file: {cfg.route_file}")
        print(f"  - surge 范围: {cfg.surge_min}-{cfg.surge_max} 辆")
        print(f"  - lane_ids 数量: {len(cfg.lane_ids)}")
        print(f"  - lane_ids: {cfg.lane_ids}")

    print("\n✓ 所有场景配置正确")


def test_env_config_auto_adaptation():
    """测试环境配置自动适配"""
    print("\n" + "=" * 80)
    print("测试 2: 环境配置自动适配")
    print("=" * 80)

    for scale in SumoSceneScale:
        print(f"\n{scale.value} 场景：")

        # 创建环境配置
        env_cfg = SumoMultiScaleEnvConfig(scale=scale)

        # 验证场景文件正确设置
        scale_cfg = SCALE_REGISTRY[scale]
        assert env_cfg.net_file == scale_cfg.net_file, "net_file 未正确设置"
        assert env_cfg.route_file == scale_cfg.route_file, "route_file 未正确设置"
        print(f"  ✓ 场景文件: {env_cfg.net_file.split('/')[-2]}/{env_cfg.net_file.split('/')[-1]}")

        # 验证 Playbook 配置
        assert len(env_cfg.playbook_specs) == 1, "应该有 1 个 Playbook"
        playbook_spec = env_cfg.playbook_specs[0]
        print(f"  ✓ Playbook: {playbook_spec.name}")

        # 验证 Playbook 参数
        params = playbook_spec.params
        print(f"  ✓ Surge 范围: {params.surge_num_vehicles_min}-{params.surge_num_vehicles_max} 辆")
        print(f"  ✓ 课程学习阶段数: {len(params.stages)}")

        # 验证阶段配置
        surge_stages = [s for s in params.stages if s.event_type.value == "traffic_surge"]
        lane_stages = [s for s in params.stages if s.event_type.value == "lane_close"]

        assert len(surge_stages) == 2, f"应该有 2 个 Surge 阶段，实际 {len(surge_stages)}"
        assert (
            len(lane_stages) == len(scale_cfg.lane_ids)
        ), "LaneClose 阶段数应等于 lane_ids 数量"

        print(f"    - Surge 阶段: {len(surge_stages)}")
        print(f"    - LaneClose 阶段: {len(lane_stages)}")

        # 验证 LaneClose 阶段使用的 lane_ids
        used_lane_ids = [s.lane_id for s in lane_stages]
        assert (
            used_lane_ids == scale_cfg.lane_ids
        ), "LaneClose 阶段使用的 lane_ids 不匹配"
        print(f"    - 使用的 lane_ids: {used_lane_ids}")

    print("\n✓ 所有场景配置自动适配正确")


def test_eval_config():
    """测试评估配置"""
    print("\n" + "=" * 80)
    print("测试 3: 评估配置")
    print("=" * 80)

    for scale in SumoSceneScale:
        print(f"\n{scale.value} 场景：")

        # 创建评估配置
        eval_cfg = SumoMultiScaleEvalEnvConfig(scale=scale)

        # 验证 max_cycles 设置
        assert eval_cfg.max_cycles == 2000, f"max_cycles 应为 2000，实际 {eval_cfg.max_cycles}"
        print(f"  ✓ max_cycles: {eval_cfg.max_cycles}")

        # 验证 Eval Playbook
        assert len(eval_cfg.eval_playbook_specs) == 1, "应该有 1 个 Eval Playbook"
        eval_playbook_spec = eval_cfg.eval_playbook_specs[0]
        print(f"  ✓ Eval Playbook: {eval_playbook_spec.name}")

        # 验证 Grid 参数
        grid_params = eval_playbook_spec.params
        scale_cfg = SCALE_REGISTRY[scale]

        assert grid_params.surge_min == scale_cfg.surge_min, "Grid surge_min 不匹配"
        assert grid_params.surge_max == scale_cfg.surge_max, "Grid surge_max 不匹配"
        assert grid_params.lane_ids == scale_cfg.lane_ids, "Grid lane_ids 不匹配"

        print(f"  ✓ Grid surge 范围: {grid_params.surge_min}-{grid_params.surge_max}")
        print(f"  ✓ Grid lane_ids 数量: {len(grid_params.lane_ids)}")
        print(f"  ✓ Grid 窗口数量: {len(grid_params.windows)}")

    print("\n✓ 所有评估配置正确")


def test_experiment_config_conversion():
    """测试配置转换为 ExperimentConfig"""
    print("\n" + "=" * 80)
    print("测试 4: 配置转换为 ExperimentConfig")
    print("=" * 80)

    from mmarl_custom.customized_envs.sumo_multi_scale.exp_config import (
        SumoMultiScaleConfig,
    )
    from mmarl.framework.core.configs.hydra_config import RunMode

    for scale in SumoSceneScale:
        print(f"\n{scale.value} 场景：")

        # 创建 Hydra 配置
        hydra_cfg = SumoMultiScaleConfig()
        hydra_cfg.mode = RunMode.TRAIN
        hydra_cfg.env_cfg = SumoMultiScaleEnvConfig(scale=scale)

        # 转换为 ExperimentConfig
        exp_cfg = hydra_cfg.to_experiment()

        # 验证转换成功
        assert exp_cfg.env_cfg.scale == scale, "scale 未正确传递"
        print(f"  ✓ 转换成功，scale = {exp_cfg.env_cfg.scale.value}")
        print(f"  ✓ env_id = {exp_cfg.env_id}")
        print(f"  ✓ algo_id = {exp_cfg.algo_id}")

    print("\n✓ 所有配置转换正确")


def main():
    """运行所有测试"""
    print("\n" + "🔬 " * 40)
    print("SUMO Multi-Scale 配置验证")
    print("🔬 " * 40)

    try:
        test_scale_registry()
        test_env_config_auto_adaptation()
        test_eval_config()
        test_experiment_config_conversion()

        print("\n" + "=" * 80)
        print("✅ 所有测试通过！")
        print("=" * 80)
        print("\n场景切换和参数自动适配功能验证成功！")
        print("\n使用方式：")
        print("  - 2x2 场景: uv run python sources/new_arch/runs/260118/sumo_2x2/config.py")
        print("  - 3x3 场景: uv run python sources/new_arch/runs/260118/sumo_3x3/config.py")
        print("  - 4x4 场景: uv run python sources/new_arch/runs/260118/sumo_4x4/config.py")
        print("\n或通过命令行切换：")
        print("  uv run python sources/new_arch/runs/260118/sumo_4x4/config.py env_cfg.scale=SMALL_2x2")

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
