"""
Overcooked Logger

继承 BaseLogger，提供 Overcooked 环境特定的日志功能。

设计原则：
- 简洁性：只覆写必要的方法
- 可扩展性：预留 Overcooked 特定指标的接口
- 复用性：最大化复用 BaseLogger 的逻辑
"""

from harl.common.base_logger import BaseLogger


class OvercookedLogger(BaseLogger):
    """
    Overcooked Logger

    提供 Overcooked 环境特定的日志功能。
    当前实现：使用 BaseLogger 的默认行为。
    """

    def __init__(self, args, algo_args, env_args, num_agents, writter, run_dir):
        """
        初始化 Overcooked Logger

        :param args: 全局参数（包含 env、algo、exp_name 等）
        :param algo_args: 算法参数（train/eval 配置）
        :param env_args: 环境参数
        :param num_agents: 智能体数量
        :param writter: TensorBoard writer
        :param run_dir: 运行目录
        """
        super(OvercookedLogger, self).__init__(
            args, algo_args, env_args, num_agents, writter, run_dir
        )
        # ════════════════════════════════════════════════════════════════
        # Overcooked 特定状态（当前为空，预留扩展）
        # ════════════════════════════════════════════════════════════════
        # 未来可添加：
        # - self.soup_delivery_count = []  # 汤送达次数
        # - self.dish_pickup_count = []    # 盘子拾取次数
        # - self.ingredient_usage = []     # 食材使用统计
        pass

    def get_task_name(self):
        """
        获取任务名称

        :return: 任务名称字符串
        """
        return "overcooked"

    # ═══════════════════════════════════════════════════════════════
    # 可选：覆写 eval_per_step() 添加 Overcooked 特定指标
    # ═══════════════════════════════════════════════════════════════
    # def eval_per_step(self, eval_data):
    #     """记录每步评估信息（Overcooked 特定）"""
    #     super().eval_per_step(eval_data)
    #
    #     # 从 eval_infos 提取 Overcooked 特定指标
    #     # 例如：self.soup_delivery_count.append(...)

    # ═══════════════════════════════════════════════════════════════
    # 可选：覆写 eval_log() 输出 Overcooked 特定统计
    # ═══════════════════════════════════════════════════════════════
    # def eval_log(self, eval_episode):
    #     """记录评估日志（Overcooked 特定）"""
    #     super().eval_log(eval_episode)
    #
    #     # 输出 Overcooked 特定统计
    #     # 例如：
    #     # print(f"Total soup deliveries: {sum(self.soup_delivery_count)}")
    #     # print(f"Average dish pickups: {np.mean(self.dish_pickup_count)}")
