"""
同步 checkpoints 模型到 mmarl_models/ 目录

遍历 ALL_CHECKPOINTS，将存在的模型目录及其同级的 config.json、progress.txt
复制到 mmarl_models/{checkpoint_name}/，并自动更新 checkpoints.py 中的路径。

复制结构：
  mmarl_models/{checkpoint_name}/
    ├── models/          # 模型文件目录
    ├── config.json      # 配置文件（如果存在）
    └── progress.txt     # 训练进度文件（如果存在）

使用方法：
  python sync_checkpoints_models.py              # 复制并更新路径
  python sync_checkpoints_models.py --dry-run   # 仅预览，不实际复制
  python sync_checkpoints_models.py --skip-update  # 复制但不更新 checkpoints.py
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path
from typing import TypedDict

# 添加项目根目录到 Python 路径
repo_root = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(repo_root))

from sources.new_arch.eval_runs.checkpoints import ALL_CHECKPOINTS


class PathMapping(TypedDict):
    """路径映射信息"""
    checkpoint_name: str
    old_path: str
    new_path: str
    exists: bool
    copied: bool


def sync_checkpoints_models(
    target_dir: Path | str = "mmarl_models",
    dry_run: bool = False,
) -> list[PathMapping]:
    """
    同步所有 checkpoint 模型到目标目录

    Args:
        target_dir: 目标目录路径（相对于仓库根目录）
        dry_run: 如果为 True，只检查不实际复制

    Returns:
        路径映射列表，包含每个 checkpoint 的处理结果
    """
    # 获取仓库根目录（与上面 sys.path 中的定义一致）
    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    target_path = repo_root / target_dir

    # 创建目标目录
    if not dry_run:
        target_path.mkdir(parents=True, exist_ok=True)

    mappings: list[PathMapping] = []
    copied_count = 0
    skipped_count = 0
    not_found_count = 0

    print(f"目标目录: {target_path}")
    print(f"模式: {'干运行（仅检查）' if dry_run else '实际复制'}")
    print("-" * 80)

    for checkpoint_name, spec in ALL_CHECKPOINTS.items():
        old_models_path = Path(spec.path)
        # models 目录的父目录（例如 result/）
        parent_dir = old_models_path.parent
        # 目标目录
        new_path = target_path / checkpoint_name

        exists = old_models_path.exists() and old_models_path.is_dir()
        copied = False

        if exists:
            if new_path.exists():
                # 目标已存在，跳过
                if not dry_run:
                    skipped_count += 1
                    print(f"[跳过] {checkpoint_name}")
                    print(f"  原路径: {old_models_path}")
                    print(f"  新路径: {new_path} (已存在)")
            else:
                # 复制 models 目录和同级的 config.json、progress.txt
                if not dry_run:
                    try:
                        # 创建目标目录
                        new_path.mkdir(parents=True, exist_ok=True)
                        
                        # 复制 models 目录
                        new_models_path = new_path / "models"
                        shutil.copytree(old_models_path, new_models_path)
                        
                        # 复制 config.json（如果存在）
                        config_json = parent_dir / "config.json"
                        if config_json.exists():
                            shutil.copy2(config_json, new_path / "config.json")
                        
                        # 复制 progress.txt（如果存在）
                        progress_txt = parent_dir / "progress.txt"
                        if progress_txt.exists():
                            shutil.copy2(progress_txt, new_path / "progress.txt")
                        
                        copied = True
                        copied_count += 1
                        print(f"[复制] {checkpoint_name}")
                        print(f"  原路径: {old_models_path}")
                        print(f"  新路径: {new_path}")
                        copied_files = ["models"]
                        if config_json.exists():
                            copied_files.append("config.json")
                        if progress_txt.exists():
                            copied_files.append("progress.txt")
                        print(f"  已复制: {', '.join(copied_files)}")
                    except Exception as e:
                        print(f"[错误] {checkpoint_name}: {e}")
                        print(f"  原路径: {old_models_path}")
                        print(f"  新路径: {new_path}")
                else:
                    print(f"[将复制] {checkpoint_name}")
                    print(f"  原路径: {old_models_path}")
                    print(f"  新路径: {new_path}")
                    print("  将复制: models, config.json (如果存在), progress.txt (如果存在)")
        else:
            not_found_count += 1
            print(f"[不存在] {checkpoint_name}")
            print(f"  路径: {old_models_path}")
            # 不存在的路径不添加到 mappings

        # 只将存在的路径添加到 mappings
        if exists:
            mappings.append(
                PathMapping(
                    checkpoint_name=checkpoint_name,
                    old_path=str(old_models_path),
                    new_path=str(new_path / "models"),  # 新路径指向 models 子目录
                    exists=exists,
                    copied=copied,
                )
            )

    print("-" * 80)
    print("统计:")
    print(f"  总计: {len(ALL_CHECKPOINTS)}")
    print(f"  复制: {copied_count}")
    print(f"  跳过: {skipped_count}")
    print(f"  不存在: {not_found_count}")

    return mappings


def update_checkpoints_file(mappings: list[PathMapping]) -> None:
    """
    更新 checkpoints.py 中的路径

    将 path 更新为新路径（mmarl_models/{checkpoint_name}/models），
    并在下一行添加注释保留旧路径。

    Args:
        mappings: 路径映射列表
    """
    # 构建路径映射字典（old_path -> new_path）
    path_mapping = {}
    for m in mappings:
        if m["exists"]:
            path_mapping[m["old_path"]] = m["new_path"]

    # 读取 checkpoints.py
    checkpoints_file = Path(__file__).parent / "checkpoints.py"
    content = checkpoints_file.read_text(encoding="utf-8")

    # 替换每个 path= 行
    lines = content.split("\n")
    new_lines = []
    i = 0
    updated_count = 0
    
    while i < len(lines):
        line = lines[i]
        
        # 检查是否是 path= 行
        path_match = re.match(r'(\s+)path="([^"]+)",?\s*$', line)
        if path_match:
            indent = path_match.group(1)
            old_path = path_match.group(2)
            
            # 查找新路径
            if old_path in path_mapping:
                new_path = path_mapping[old_path]
                # 更新 path 行
                new_lines.append(f'{indent}path="{new_path}",')
                # 添加注释行保留旧路径
                new_lines.append(f'{indent}# 原路径: {old_path}')
                updated_count += 1
            else:
                # 没有找到映射，保留原行
                new_lines.append(line)
        else:
            new_lines.append(line)
        
        i += 1

    # 写回文件
    checkpoints_file.write_text("\n".join(new_lines), encoding="utf-8")
    print(f"\n已更新 {checkpoints_file}")
    print(f"共更新 {updated_count} 个路径")


if __name__ == "__main__":
    import sys

    dry_run = "--dry-run" in sys.argv
    skip_update = "--skip-update" in sys.argv

    mappings = sync_checkpoints_models(dry_run=dry_run)

    # 更新 checkpoints.py（如果不是 dry-run 且未跳过更新）
    if not dry_run and not skip_update and mappings:
        update_checkpoints_file(mappings)
    elif not dry_run:
        # 输出映射信息（用于调试）
        print("\n" + "=" * 80)
        print("路径映射:")
        print("=" * 80)
        for m in mappings:
            if m["exists"]:
                print(f"{m['checkpoint_name']}: {m['old_path']} -> {m['new_path']}")
