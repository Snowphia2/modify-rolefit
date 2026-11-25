"""汇总基准较薄弱8处的50ms细化边界，并绘制区间表格。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.transforms import Bbox

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'packages/fast-om'))


def main():
    from vsg_bench.frontier import frontier_summary
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('root',type=Path)
    args=p.parse_args()
    folder=args.root/'fine_005s'
    jobs=json.loads((folder/'jobs.json').read_text())
    rows=[]
    for job in jobs:
        row={'bus':job['bus']}
        for method in ['fixed','tdmpc2']:
            path=folder/f'shard{job["shard"]}'/f'bus{job["bus"]:03}'/f'{method}.json'
            records=json.loads(path.read_text())
            summary=frontier_summary([r['duration'] for r in records],[r['survived'] for r in records])
            row[method+'_pass_s']=summary['continuous_through_s']
            row[method+'_fail_s']=summary['first_failure_s']
            row[method+'_nonmonotonic']=summary['nonmonotonic']
        row['lower_bound_change_s']=round(row['tdmpc2_pass_s']-row['fixed_pass_s'],4)
        rows.append(row)
    with (folder/'fine_comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (folder/'fine_comparison.json').write_text(json.dumps(rows,indent=2))
    def interval(row,method):
        return f'[{row[method+"_pass_s"]:.2f}, {row[method+"_fail_s"]:.2f})'
    fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    plt.rcParams['font.family']=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name()
    fig,ax=plt.subplots(figsize=(12,6))
    ax.axis('off')
    cells=[[str(r['bus']),interval(r,'fixed'),interval(r,'tdmpc2'),f'{r["lower_bound_change_s"]:+.2f}'] for r in rows]
    table=ax.table(cellText=cells,colLabels=['故障母线','固定M/D边界 / 秒','冻结TD-MPC2边界 / 秒','通过下界变化 / 秒'],
                   colWidths=[.15,.30,.32,.23],cellLoc='center',bbox=Bbox.from_bounds(0,.12,1,.80))
    table.auto_set_font_size(False)
    table.set_fontsize(14)
    for (i,j),cell in table.get_celld().items():
        cell.set_edgecolor('white')
        if i==0:
            cell.set_facecolor('#17324D')
            cell.set_text_props(color='white',weight='bold')
        else:
            cell.set_facecolor('#E8F3F1' if i%2 else '#F5F7FA')
            if j==3:
                value=rows[i-1]['lower_bound_change_s']
                cell.set_text_props(color='#008577' if value>0 else '#B44435' if value<0 else '#536578',weight='bold')
    ax.set_title('IEEE118：固定基准较薄弱8处的CCT边界细化',fontsize=20,pad=18)
    ax.text(0,.025,'步长0.05秒；区间左端通过、右端失步；统一观察至15秒。',transform=ax.transAxes,fontsize=12,color='#536578')
    fig.tight_layout()
    fig.savefig(folder/'薄弱母线CCT细化表.png',dpi=200)
    fig.savefig(folder/'薄弱母线CCT细化表.svg')
    plt.close(fig)
    section=['\n## 较薄弱8处的0.05秒细化\n',
             '按固定基准通过下界从小到大选择，编号打破并列；细化两组原边界覆盖的区间。区间左端通过、右端失步。\n',
             '|故障母线|固定M/D边界 / s|TD-MPC2边界 / s|通过下界变化 / s|',
             '|---|---|---|---:|']
    for r in rows:
        section.append(f'|{r["bus"]}|{interval(r,"fixed")}|{interval(r,"tdmpc2")}|{r["lower_bound_change_s"]:+.2f}|')
    (folder/'细化结果.md').write_text('\n'.join(section)+'\n')
    print(json.dumps(rows,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
