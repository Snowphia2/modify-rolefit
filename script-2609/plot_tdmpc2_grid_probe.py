"""导出TD-MPC2电网接口短试验的频率与连续控制轨迹。"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = np.load(args.output/'frozen_trajectory.npz')
    font = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    fontManager.addfont(font)
    plt.rcParams['font.family'] = FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    time, frequency, parameters = data['time'], data['frequency'], data['parameters']
    fig, axes = plt.subplots(3,1,figsize=(10,9),sharex=True)
    axes[0].plot(time,1000*(frequency-60),lw=.7,alpha=.3,color='#008577')
    axes[0].set_ylabel('54台VSG频差 / mHz')
    for i,label in enumerate(['惯量 M','阻尼 D']):
        axes[i+1].plot(time[1:],parameters[:,:,i],lw=.7,alpha=.3,color='#17324D' if i==0 else '#875CA8')
        axes[i+1].set_ylabel(label)
    for ax in axes:
        ax.axvspan(.2,.4,color='#ED7B00',alpha=.12)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(alpha=.15)
    axes[-1].set_xlabel('仿真时间 / 秒（橙色：母线59增加10 MW负荷）')
    fig.suptitle('官方TD-MPC2：54台VSG独立连续控制\n每台仅1次更新，图示为接口验证，不代表正式训练效果',fontsize=15)
    fig.tight_layout()
    fig.savefig(args.output/'continuous_control_preview.png',dpi=180)
    fig.savefig(args.output/'continuous_control_preview.svg')
    print(args.output/'continuous_control_preview.png')


if __name__=='__main__':
    main()
