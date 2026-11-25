"""
═══════════════════════════════════════════════════════════════════
统计工具函数
═══════════════════════════════════════════════════════════════════
从eval.py迁移的核心统计函数，添加完整类型注释。

这些函数被设计用于metrics的compute()方法中，
提供统一的统计计算接口。

设计原则：
- 纯函数：无副作用，不修改输入
- 类型安全：完整的类型注释
- 灵活配置：支持可选参数自定义统计行为

依赖关系：
- 无外部依赖，纯工具函数
"""

import math
from typing import Any, Dict, List, Optional


def frequency_distribution_dicts(
    data: List[float],
    key_name: str,
    start_at: Optional[float] = None,
    end_at: Optional[float] = None,
    step: Optional[float] = None,
) -> Dict[str, int]:
    """
    计算数据的频率分布（支持小数步长）

    将数据分组到bins中，统计每个bin的频率。

    Args:
        data: 数据列表
        key_name: 键名前缀
        start_at: 起始值，默认为数据最小值向下取整
        end_at: 结束值，默认为数据最大值向上取整
        step: 步长（可为小数），默认为(end_at - start_at) / 10

    Returns:
        频率分布字典，格式：{"key_name_[0-5]": count, "key_name_[5-10]": count, ...}

    Example:
        >>> data = [1.5, 2.3, 3.7, 5.1, 6.8]
        >>> frequency_distribution_dicts(data, "value", 0, 10, 2)
        {"value_[0-2]": 2, "value_[2-4]": 1, "value_[4-6]": 1, "value_[6-8]": 1, "value_[8-10]": 0}

    Note:
        - bins是左闭右开区间 [left, right)
        - 支持小数步长，精度保留到小数点后两位
    """
    if not data:
        return {}

    if start_at is None:
        start_at = math.floor(min(data))
    if end_at is None:
        end_at = math.ceil(max(data))
    if step is None:
        step = (end_at - start_at) / 10
    if step == 0:
        step = 1

    # 构建bins（支持小数步长）
    bins: List[tuple[float, float]] = []
    current: float = start_at
    while current < end_at:
        bins.append((current, min(current + step, end_at)))
        current += step

    # 统计频率
    frequency_distribution: Dict[str, int] = {}
    for left, right in bins:
        # 格式化：保留小数点后两位，去除尾部0和小数点
        left_str: str = f"{left:.2f}".rstrip("0").rstrip(".")
        right_str: str = f"{right:.2f}".rstrip("0").rstrip(".")
        count: int = sum(1 for x in data if left <= x < right)
        frequency_distribution[f"{key_name}_[{left_str}-{right_str}]"] = count

    return frequency_distribution


def frequency_larger_than_dicts(
    data: List[float],
    key_name: str,
    start_at: Optional[float] = None,
    end_at: Optional[float] = None,
    step: Optional[float] = None,
) -> Dict[str, int]:
    """
    计算大于等于某阈值的频率分布（支持小数步长）

    对于每个阈值，统计有多少数据点 >= 该阈值。

    Args:
        data: 数据列表
        key_name: 键名前缀
        start_at: 起始阈值，默认为数据最小值向下取整
        end_at: 结束阈值，默认为数据最大值向上取整
        step: 步长（可为小数），默认为(end_at - start_at) / 10

    Returns:
        频率分布字典，格式：{"key_name > 0": count, "key_name > 5": count, ...}

    Example:
        >>> data = [1.5, 2.3, 3.7, 5.1, 6.8]
        >>> frequency_larger_than_dicts(data, "value", 0, 10, 2)
        {"value > 0": 5, "value > 2": 4, "value > 4": 2, "value > 6": 1, "value > 8": 0}

    Note:
        - 统计的是 >= 阈值的数量（包含等于）
        - 支持小数步长，精度保留到小数点后两位
    """
    if not data:
        return {}

    if start_at is None:
        start_at = math.floor(min(data))
    if end_at is None:
        end_at = math.ceil(max(data))
    if step is None:
        step = (end_at - start_at) / 10
    if step == 0:
        step = 1

    # 构建阈值列表（支持小数步长）
    thresholds: List[float] = []
    current: float = start_at
    while current < end_at:
        thresholds.append(current)
        current += step

    # 统计频率
    frequency_distribution: Dict[str, int] = {}
    for threshold in thresholds:
        threshold_str: str = f"{threshold:.2f}".rstrip("0").rstrip(".")
        count: int = sum(1 for x in data if x >= threshold)
        frequency_distribution[f"{key_name} > {threshold_str}"] = count

    return frequency_distribution


def frequency_larger_than_percentage_dicts(
    data: List[float],
    key_name: str,
    start_at: Optional[float] = None,
    end_at: Optional[float] = None,
    step: Optional[float] = None,
) -> Dict[str, float]:
    """
    计算大于等于某阈值的百分比分布（支持小数步长）

    对于每个阈值，统计有多少数据点 >= 该阈值，并转换为百分比。

    Args:
        data: 数据列表
        key_name: 键名前缀
        start_at: 起始阈值，默认为数据最小值向下取整
        end_at: 结束阈值，默认为数据最大值向上取整
        step: 步长（可为小数），默认为(end_at - start_at) / 10

    Returns:
        百分比分布字典，格式：{"key_name > 0 %": percentage, "key_name > 5 %": percentage, ...}
        百分比值为 0-100 之间的浮点数

    Example:
        >>> data = [1.5, 2.3, 3.7, 5.1, 6.8]
        >>> frequency_larger_than_percentage_dicts(data, "value", 0, 10, 2)
        {"value > 0 %": 100.0, "value > 2 %": 80.0, "value > 4 %": 40.0, "value > 6 %": 20.0, "value > 8 %": 0.0}

    Note:
        - 统计的是 >= 阈值的数量（包含等于），然后除以总数乘以 100
        - 支持小数步长，精度保留到小数点后两位
        - 如果数据为空，返回空字典
    """
    if not data:
        return {}

    total = len(data)
    if total == 0:
        return {}

    if start_at is None:
        start_at = math.floor(min(data))
    if end_at is None:
        end_at = math.ceil(max(data))
    if step is None:
        step = (end_at - start_at) / 10
    if step == 0:
        step = 1

    # 构建阈值列表（支持小数步长）
    thresholds: List[float] = []
    current: float = start_at
    while current < end_at:
        thresholds.append(current)
        current += step

    # 统计百分比
    percentage_distribution: Dict[str, float] = {}
    for threshold in thresholds:
        threshold_str: str = f"{threshold:.2f}".rstrip("0").rstrip(".")
        count: int = sum(1 for x in data if x >= threshold)
        percentage: float = (count / total) * 100.0
        percentage_distribution[f"{key_name} > {threshold_str} %"] = percentage

    return percentage_distribution


def statistics_dicts(
    data: List[float],
    key_name: str,
    choices: List[str] | None = None,
    freq_distribute_args: Optional[Dict[str, Any]] = None,
    freq_larger_than_args: Optional[Dict[str, Any]] = None,
    freq_larger_than_percentage_args: Optional[Dict[str, Any]] = None,
) -> Dict[str, float | int | str]:
    """
    统一的统计接口

    根据choices选项计算多种统计指标。
    这是核心函数，所有metrics的compute()方法应该使用它。

    Args:
        data: 数据列表
        key_name: 键名前缀
        choices: 统计选项列表，可选：
            - "cnt": 计数
            - "avg": 平均值
            - "sum": 求和
            - "var": 方差
            - "std": 标准差
            - "freq_distribute": 频率分布（展平到顶层）
            - "freq_larger_than": 大于阈值的频率（展平到顶层）
            - "freq_larger_than_percentage": 大于阈值的百分比（展平到顶层）
            默认为["cnt", "avg", "sum", "freq_distribute", "freq_larger_than"]
        freq_distribute_args: 传递给frequency_distribution_dicts的参数
        freq_larger_than_args: 传递给frequency_larger_than_dicts的参数
        freq_larger_than_percentage_args: 传递给frequency_larger_than_percentage_dicts的参数

    Returns:
        统计结果字典（扁平结构），key为统计指标名，value为统计值

    Example:
        >>> data = [1.5, 2.3, 3.7, 5.1, 6.8]
        >>> statistics_dicts(
        ...     data,
        ...     "angle",
        ...     choices=["cnt", "avg", "freq_larger_than"],
        ...     freq_larger_than_args={"start_at": 0, "end_at": 10, "step": 2}
        ... )
        {
            "angle_cnt": 5,
            "angle_avg": 3.88,
            "angle > 0": 5,
            "angle > 2": 4,
            ...
        }

    Note:
        - 如果data为空，avg会返回"N/A"
        - freq_distribute、freq_larger_than 和 freq_larger_than_percentage 的结果会直接展平到顶层，便于 eval 日志显示
    """
    if choices is None:
        choices = ["cnt", "avg", "sum", "freq_distribute", "freq_larger_than"]

    if freq_distribute_args is None:
        freq_distribute_args = {}

    if freq_larger_than_args is None:
        freq_larger_than_args = {}

    if freq_larger_than_percentage_args is None:
        freq_larger_than_percentage_args = {}

    statistics_dict: Dict[str, Any] = {}

    for choice in choices:
        if choice == "cnt":
            statistics_dict[f"{key_name}_cnt"] = len(data)

        elif choice == "avg":
            if len(data) > 0:
                statistics_dict[f"{key_name}_avg"] = sum(data) / len(data)
            else:
                statistics_dict[f"{key_name}_avg"] = "N/A"

        elif choice == "sum":
            statistics_dict[f"{key_name}_sum"] = sum(data)

        elif choice == "var":
            if len(data) > 1:
                mean = sum(data) / len(data)
                variance = sum((x - mean) ** 2 for x in data) / len(data)
                statistics_dict[f"{key_name}_var"] = variance
            else:
                statistics_dict[f"{key_name}_var"] = 0.0

        elif choice == "std":
            if len(data) > 1:
                mean = sum(data) / len(data)
                variance = sum((x - mean) ** 2 for x in data) / len(data)
                statistics_dict[f"{key_name}_std"] = math.sqrt(variance)
            else:
                statistics_dict[f"{key_name}_std"] = 0.0

        elif choice == "freq_distribute":
            # 展平频率分布结果到顶层，便于 eval 日志显示
            freq_dict = frequency_distribution_dicts(data, key_name, **freq_distribute_args)
            statistics_dict.update(freq_dict)

        elif choice == "freq_larger_than":
            # 展平阈值频率结果到顶层，便于 eval 日志显示
            freq_dict = frequency_larger_than_dicts(data, key_name, **freq_larger_than_args)
            statistics_dict.update(freq_dict)

        elif choice == "freq_larger_than_percentage":
            # 展平阈值百分比结果到顶层，便于 eval 日志显示
            percentage_dict = frequency_larger_than_percentage_dicts(
                data, key_name, **freq_larger_than_percentage_args
            )
            statistics_dict.update(percentage_dict)

    return statistics_dict

