"""
HARL 环境工厂基类

设计原则：
- 每个环境对应一个工厂类
- 工厂类负责创建 train/eval/render 三种环境实例
- 基类处理 VecEnv 封装和 seed 设置等公共逻辑
"""

from abc import ABC, abstractmethod
from typing import Any


class BaseEnvFactory(ABC):
    """
    HARL 环境工厂基类

    职责：
    - 定义创建环境实例的抽象接口
    - 处理 VecEnv 封装、seed 设置等公共逻辑
    - 子类只需实现三个方法：创建 train/eval/render 环境实例
    """

    # 子类必须定义
    env_name: str

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 子类必须实现：创建单个环境实例
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    @abstractmethod
    def _create_train_instance(self, env_args: dict[str, Any]) -> Any:
        """
        创建训练环境实例

        :param env_args: 环境参数字典
        :return: 环境实例
        """
        pass

    @abstractmethod
    def _create_eval_instance(self, env_args: dict[str, Any]) -> Any:
        """
        创建评估环境实例

        :param env_args: 环境参数字典
        :return: 环境实例
        """
        pass

    @abstractmethod
    def _create_render_instance(
        self, env_args: dict[str, Any]
    ) -> tuple[Any, bool, bool, bool, int]:
        """
        创建渲染环境实例

        :param env_args: 环境参数字典
        :return: (env, manual_render, manual_expand_dims, manual_delay, env_num)
        """
        pass

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 公共方法：返回 VecEnv，供 envs_tools.py 调用
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def make_train_env(
        self, seed: int, n_threads: int, env_args: dict[str, Any]
    ) -> Any:
        """
        创建训练 VecEnv

        :param seed: 随机种子
        :param n_threads: 并行环境数量
        :param env_args: 环境参数字典
        :return: VecEnv 实例
        """
        from harl.envs.env_wrappers import ShareSubprocVecEnv, ShareDummyVecEnv

        def get_env_fn(rank: int):
            def init_env():
                env = self._create_train_instance(env_args)
                env.seed(seed + rank * 1000)
                return env

            return init_env

        if n_threads == 1:
            return ShareDummyVecEnv([get_env_fn(0)])
        return ShareSubprocVecEnv([get_env_fn(i) for i in range(n_threads)])

    def make_eval_env(
        self, seed: int, n_threads: int, env_args: dict[str, Any]
    ) -> Any:
        """
        创建评估 VecEnv

        :param seed: 随机种子
        :param n_threads: 并行环境数量
        :param env_args: 环境参数字典
        :return: VecEnv 实例
        """
        from harl.envs.env_wrappers import ShareSubprocVecEnv, ShareDummyVecEnv

        def get_env_fn(rank: int):
            def init_env():
                env = self._create_eval_instance(env_args)
                env.seed(seed * 50000 + rank * 10000)
                return env

            return init_env

        if n_threads == 1:
            return ShareDummyVecEnv([get_env_fn(0)])
        return ShareSubprocVecEnv([get_env_fn(i) for i in range(n_threads)])

    def make_render_env(
        self, seed: int, env_args: dict[str, Any], n_threads: int = 1
    ) -> tuple[Any, bool, bool, bool, int]:
        """
        创建渲染环境

        :param seed: 随机种子
        :param env_args: 环境参数字典
        :param n_threads: 并行环境数量（默认 1，串行模式）
        :return: (env, manual_render, manual_expand_dims, manual_delay, env_num)
        """
        if n_threads == 1:
            # 串行模式：单个环境
            env, manual_render, manual_expand_dims, manual_delay, env_num = (
                self._create_render_instance(env_args)
            )
            env.seed(seed * 60000)
            return env, manual_render, manual_expand_dims, manual_delay, env_num
        else:
            # 并行模式：创建 VecEnv
            return self._make_render_vecenv(seed, n_threads, env_args)

    def _make_render_vecenv(
        self, seed: int, n_threads: int, env_args: dict[str, Any]
    ) -> tuple[Any, bool, bool, bool, int]:
        """
        创建并行渲染 VecEnv

        :param seed: 随机种子
        :param n_threads: 并行环境数量
        :param env_args: 环境参数字典
        :return: (VecEnv, manual_render, manual_expand_dims, manual_delay, env_num)
        """
        from harl.envs.env_wrappers import ShareSubprocVecEnv, ShareDummyVecEnv

        def get_env_fn(rank: int):
            def init_env():
                # 复用 _create_render_instance 创建单个环境
                env, _, _, _, _ = self._create_render_instance(env_args)
                env.seed(seed * 60000 + rank * 1000)
                return env

            return init_env

        if n_threads == 1:
            vecenv = ShareDummyVecEnv([get_env_fn(0)])
        else:
            vecenv = ShareSubprocVecEnv([get_env_fn(i) for i in range(n_threads)])

        # 并行模式：manual_expand_dims=False（VecEnv 已处理维度）
        # manual_render=True（需要手动调用 render）
        return vecenv, True, False, False, n_threads

