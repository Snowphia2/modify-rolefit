"""
Checkpoint 解析器：处理本地查找和 wandb 下载逻辑
"""

from pathlib import Path
from common_logger import get_logger

logger = get_logger(__name__)


def resolve_checkpoint_from_run(
    run_name: str,
    results_base_dir: Path,
    wandb_specific_project: str | None = None,
) -> Path:
    """
    从 run name 解析 checkpoint 路径

    优先级：
    1. 本地查找（按时间戳匹配）
    2. wandb 下载

    :param run_name: wandb run name 格式（MMDD-HHmm-ss-mmm-{env_name}[-mnemonic]）
    :param results_base_dir: 本地 results 目录
    :param wandb_specific_project: 模型所在的 wandb project（格式：project）
    :return: checkpoint 路径
    :raises ValueError: 如果无法解析路径
    """
    # 解析 run_name：MMDD-HHmm-ss-mmm-{env_name}[-mnemonic]
    parts = run_name.split("-")
    if len(parts) < 4:
        raise ValueError(
            f"Invalid run name format: {run_name}. "
            "Expected format: MMDD-HHmm-ss-mmm-{env_name}[-mnemonic]"
        )

    mmdd = parts[0]
    hhmm = parts[1]
    ss = parts[2]
    mmm = parts[3]

    # 1. 本地查找
    local_path = _find_local_checkpoint(results_base_dir, mmdd, hhmm, ss, mmm)
    if local_path:
        logger.info("✓ 找到本地 checkpoint: %s", local_path)
        return local_path

    # 2. wandb 下载
    logger.info("本地未找到 checkpoint，尝试从 wandb 下载: %s", run_name)
    return _download_from_wandb(run_name, wandb_specific_project)


def _find_local_checkpoint(
    results_base_dir: Path, mmdd: str, hhmm: str, ss: str, mmm: str
) -> Path | None:
    """
    在本地查找 checkpoint（按时间戳匹配）

    查找模式：26{MMDD}/{HHmm}/{ss}-{mmm}-*/train/result/models/

    :param results_base_dir: results 基础目录
    :param mmdd: 月日（MMDD）
    :param hhmm: 时分（HHmm）
    :param ss: 秒（ss）
    :param mmm: 毫秒（mmm）
    :return: checkpoint 路径，如果未找到则返回 None
    """
    # 构造日期目录：26{MMDD}
    date_dir = results_base_dir / f"26{mmdd}"
    if not date_dir.exists():
        return None

    # 查找时间目录：{HHmm}
    time_dir = date_dir / hhmm
    if not time_dir.exists():
        return None

    # 查找匹配的 run_group：{ss}-{mmm}-*
    matching_dirs: list[Path] = []
    for run_group_dir in time_dir.iterdir():
        if not run_group_dir.is_dir():
            continue

        # 检查是否匹配时间戳格式：{ss}-{mmm}-{env_name}
        run_group_name = run_group_dir.name
        if run_group_name.startswith(f"{ss}-{mmm}-"):
            train_dir = run_group_dir / "train"
            models_dir = train_dir / "result" / "models"
            if models_dir.exists():
                matching_dirs.append(models_dir)

    # 唯一性检查
    if len(matching_dirs) == 0:
        return None
    elif len(matching_dirs) == 1:
        return matching_dirs[0]
    else:
        # 多个匹配，报错
        raise ValueError(
            f"找到多个匹配的 checkpoint 目录（时间戳 {mmdd}-{hhmm}-{ss}-{mmm}）:\n"
            + "\n".join(f"  - {d}" for d in matching_dirs)
            + "\n请使用更精确的 run name 或使用 path 直接指定"
        )


def _download_from_wandb(run_name: str, wandb_specific_project: str | None) -> Path:
    """
    从 wandb 下载模型

    :param run_name: 模型 artifact 名称
    :param wandb_specific_project: 模型所在的 wandb project
    :return: 下载后的本地路径
    :raises ValueError: 如果下载失败
    """
    import wandb

    # 构造 artifact 名称
    if wandb_specific_project:
        # 跨 project 下载：project/model_name:latest
        artifact_name = f"{wandb_specific_project}/{run_name}:latest"
    else:
        # 当前 project：model_name:latest
        artifact_name = f"{run_name}:latest"

    try:
        # 使用 use_model 下载（wandb 会自动处理缓存）
        downloaded_path = wandb.use_model(name=artifact_name)
        logger.info("✓ 从 wandb 下载 checkpoint: %s", downloaded_path)
        return Path(downloaded_path)
    except Exception as e:
        raise ValueError(
            f"无法从 wandb 下载模型 '{artifact_name}': {e}\n"
            "请检查：\n"
            "  1. run name 是否正确\n"
            "  2. wandb_specific_project 是否正确（如果跨 project）\n"
            "  3. 是否有权限访问该模型"
        ) from e

