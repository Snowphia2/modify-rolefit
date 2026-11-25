"""
吸引域结果分析工具

提供结果可视化和统计分析功能。
"""

import json
from pathlib import Path
from typing import Any

try:
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    HAS_VISUALIZATION = True
except ImportError:
    HAS_VISUALIZATION = False
    pd = None  # type: ignore
    plt = None  # type: ignore
    sns = None  # type: ignore


class BasinOfAttractionAnalyzer:
    """
    吸引域结果分析和可视化工具

    提供以下功能：
    - 加载结果字典并转换为 DataFrame
    - 生成热力图（角度 × 坡长）
    - 导出统计摘要
    """

    def __init__(self):
        """初始化分析器"""
        if not HAS_VISUALIZATION:
            raise ImportError(
                "需要安装 pandas, matplotlib, seaborn 才能使用可视化功能。"
                "请运行: pip install pandas matplotlib seaborn"
            )

    def load_results(self, result_dict: dict[str, float]) -> "pd.DataFrame":
        """
        解析结果字典为 DataFrame

        :param result_dict: 结果字典，键为 "angle_{angle}_length_{length}"，值为成功率
        :return: DataFrame，包含 angle, slope_length, success_rate 列
        """
        if pd is None:
            raise ImportError("pandas 未安装")

        data = []
        for key, success_rate in result_dict.items():
            # 解析 "angle_10_length_5" 格式
            parts = key.split("_")
            if len(parts) >= 4 and parts[0] == "angle" and parts[2] == "length":
                try:
                    angle = float(parts[1])
                    length = int(parts[3])
                    data.append(
                        {
                            "angle": angle,
                            "slope_length": length,
                            "success_rate": success_rate,
                        }
                    )
                except (ValueError, IndexError):
                    # 跳过无法解析的键
                    continue

        return pd.DataFrame(data)

    def plot_heatmap(
        self,
        df: "pd.DataFrame",
        save_path: Path | str,
        figsize: tuple[int, int] = (12, 6),
    ) -> None:
        """
        生成热力图：横轴角度，纵轴坡长，颜色表示成功率

        :param df: DataFrame，包含 angle, slope_length, success_rate 列
        :param save_path: 保存路径
        :param figsize: 图片大小
        """
        if pd is None or plt is None or sns is None:
            raise ImportError("可视化库未安装")

        # 创建透视表
        pivot = df.pivot(index="slope_length", columns="angle", values="success_rate")

        # 绘制热力图
        plt.figure(figsize=figsize)
        sns.heatmap(
            pivot,
            annot=True,
            fmt=".2f",
            cmap="RdYlGn",
            vmin=0.0,
            vmax=1.0,
            cbar_kws={"label": "Success Rate"},
        )
        plt.title("Basin of Attraction: Success Rate")
        plt.xlabel("Angle (degrees)")
        plt.ylabel("Slope Length (steps)")
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()

    def export_summary(self, df: "pd.DataFrame", save_path: Path | str) -> None:
        """
        导出统计摘要：JSON 格式

        :param df: DataFrame，包含 angle, slope_length, success_rate 列
        :param save_path: 保存路径
        """
        if pd is None:
            raise ImportError("pandas 未安装")

        summary: dict[str, Any] = {
            "total_tests": len(df),
            "overall_success_rate": float(df["success_rate"].mean()),
            "per_length": df.groupby("slope_length")["success_rate"].mean().to_dict(),
            "per_angle": df.groupby("angle")["success_rate"].mean().to_dict(),
        }

        # 计算临界角度（成功率 < 0.5 的最小角度）
        if len(df) > 0:
            critical_angles = []
            for length in df["slope_length"].unique():
                length_df = df[df["slope_length"] == length]
                failed_df = length_df[length_df["success_rate"] < 0.5]
                if len(failed_df) > 0:
                    critical_angle = float(failed_df["angle"].min())
                    critical_angles.append(
                        {
                            "slope_length": int(length),
                            "critical_angle": critical_angle,
                        }
                    )
            summary["critical_angles"] = critical_angles

        with open(save_path, "w") as f:
            json.dump(summary, f, indent=2)




