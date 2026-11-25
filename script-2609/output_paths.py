"""新实验的输出约定：outputs-2609/北京时间日期/实验名。"""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def dated_output(experiment: str) -> Path:
    """只计算路径，不创建目录；覆盖策略由各实验脚本决定。"""
    day = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%y%m%d')
    return Path('outputs-2609') / day / experiment
