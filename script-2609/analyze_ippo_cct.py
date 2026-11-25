"""汇总固定M/D、冻结IPPO、冻结TD-MPC2的相同故障评价。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.font_manager import FontProperties,fontManager
from matplotlib.transforms import Bbox
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'packages/fast-om'))
METHODS=['fixed','ippo','tdmpc2']
NAMES={'fixed':'固定M/D','ippo':'IPPO（100800步）','tdmpc2':'TD-MPC2（每台1次更新）'}


def read_groups(root,ippo_root):
    groups={}
    for folder,methods in [(root,['fixed','tdmpc2']),(ippo_root,['ippo'])]:
        for method in methods:
            for path in folder.glob(f'shard*/bus*/{method}.json'):
                values=json.loads(path.read_text())
                groups[values[0]['bus'],method]=values
    return groups


def summarize(groups,buses):
    from vsg_bench.frontier import frontier_summary
    rows=[]
    for bus in buses:
        row={'bus':bus}
        for method in METHODS:
            records=groups[bus,method]
            s=frontier_summary([r['duration'] for r in records],[r['survived'] for r in records])
            for key in ['continuous_through_s','first_failure_s','nonmonotonic','upper_scan_passed']:
                row[method+'_'+key]=s[key]
        rows.append(row)
    return rows


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def interval(row,method):
    lo,hi=row[method+'_continuous_through_s'],row[method+'_first_failure_s']
    if lo is None:
        return '无通过下界'
    return f'≥{lo:.2f}' if hi is None else f'[{lo:.2f}, {hi:.2f})'


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('root',type=Path)
    args=p.parse_args()
    groups=read_groups(args.root,args.root/'ippo')
    assert all((bus,m) in groups for bus in range(1,119) for m in METHODS),'Full scan incomplete'
    durations=[r['duration'] for r in groups[1,'fixed']]
    assert all([r['duration'] for r in records]==durations for records in groups.values())
    rows=summarize(groups,list(range(1,119)))
    out=args.root/'ippo_comparison'
    out.mkdir(exist_ok=True)
    write_csv(out/'three_method_cct.csv',rows)
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    fontManager.addfont(font)
    plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False})
    fig,axes=plt.subplots(1,3,figsize=(23,9))
    for ax,method in zip(axes,METHODS,strict=True):
        values=np.full((10,12),np.nan)
        for r in rows:
            values[(r['bus']-1)//12,(r['bus']-1)%12]=r[method+'_continuous_through_s']
        image=ax.imshow(values,cmap='RdYlGn',vmin=0,vmax=3)
        for r in rows:
            index=r['bus']-1
            value=r[method+'_continuous_through_s']
            label='—' if value is None else ('≥' if r[method+'_upper_scan_passed'] else '')+f'{value:.1f}'
            ax.text(index%12,index//12,f'{r["bus"]}\n{label}',ha='center',va='center',fontsize=8,
                    color='white' if value is not None and value>2.5 else '#17324D')
        ax.set_title(NAMES[method],fontsize=17)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(image,ax=ax,shrink=.7,label='连续通过下界 / 秒')
    fig.suptitle('IEEE118逐母线CCT初扫｜三种冻结控制，相同故障条件\n故障位置×8种持续时间；观察至15秒；≥3表示达到扫描上限',fontsize=20)
    fig.tight_layout(rect=(0,0,1,.9))
    fig.savefig(out/'三方法CCT热力表.png',dpi=180)
    fig.savefig(out/'三方法CCT热力表.svg')
    plt.close(fig)
    stats={}
    for method in ['ippo','tdmpc2']:
        delta=[r[method+'_continuous_through_s']-r['fixed_continuous_through_s'] for r in rows]
        stats[method]=dict(improved=sum(d>0 for d in delta),worsened=sum(d<0 for d in delta),same=sum(d==0 for d in delta),
            above_limit=sum(r[method+'_upper_scan_passed'] for r in rows),
            nonmonotonic_buses=[r['bus'] for r in rows if r[method+'_nonmonotonic']])
    outcomes=[dict(duration=d,**{m:[b for b in range(1,119) if not groups[b,m][i]['survived']] for m in METHODS})
              for i,d in enumerate(durations)]
    (out/'analysis.json').write_text(json.dumps(dict(comparison_vs_fixed=stats,outcomes=outcomes),indent=2))
    fig,axes=plt.subplots(3,1,figsize=(22,8),sharex=True)
    for ax,method in zip(axes,METHODS,strict=True):
        matrix=np.array([[int(r['survived']) for r in groups[b,method]] for b in range(1,119)]).T
        ax.imshow(matrix,origin='lower',aspect='auto',cmap=ListedColormap(['#D86650','#48A99A']),vmin=0,vmax=1)
        ax.set_title(NAMES[method])
        ax.set_ylabel('故障持续时间 / 秒')
        ax.set_yticks(range(len(durations)),[str(d) for d in durations])
    axes[-1].set_xticks(np.arange(0,118,5),np.arange(1,119,5))
    axes[-1].set_xlabel('故障母线编号；绿色通过，红色失步')
    fig.tight_layout()
    fig.savefig(out/'三方法失步位置.png',dpi=180)
    plt.close(fig)
    fine_jobs=json.loads((args.root/'fine_005s/jobs.json').read_text())
    fine_groups=read_groups(args.root/'fine_005s',args.root/'ippo/fine_005s')
    for job in fine_jobs:
        bus=job['bus']
        records={r['duration']:r for r in groups[bus,'ippo']}
        for r in fine_groups[bus,'ippo']:
            if r['duration'] in records:
                assert r['survived']==records[r['duration']]['survived']
            records[r['duration']]=r
        for path in (args.root/'ippo/fine_extra').glob(f'shard*/bus{bus:03}/ippo.json'):
            for r in json.loads(path.read_text()):
                if r['duration'] in records:
                    assert r['survived']==records[r['duration']]['survived']
                records[r['duration']]=r
        fine_groups[bus,'ippo']=[records[d] for d in sorted(records)]
    fine_rows=summarize(fine_groups,[r['bus'] for r in fine_jobs])
    write_csv(out/'three_method_fine.csv',fine_rows)
    cells=[[str(r['bus']),*[interval(r,m) for m in METHODS]] for r in fine_rows]
    fig,ax=plt.subplots(figsize=(13,6))
    ax.axis('off')
    table=ax.table(cellText=cells,colLabels=['故障母线','固定M/D / 秒','冻结IPPO / 秒','冻结TD-MPC2 / 秒'],
        colWidths=[.13,.29,.29,.29],cellLoc='center',bbox=Bbox.from_bounds(0,.12,1,.8))
    table.auto_set_font_size(False)
    table.set_fontsize(14)
    for (i,j),cell in table.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor('#17324D' if i==0 else '#E8F3F1' if i%2 else '#F5F7FA')
        if i==0:
            cell.set_text_props(color='white',weight='bold')
    ax.set_title('相同8个薄弱位置：加入已有IPPO的0.05秒细化比较',fontsize=19,pad=18)
    ax.text(0,.025,'区间左端通过、右端失步；IPPO沿用同一细化时长列表，端点外边界另标≥。',transform=ax.transAxes,fontsize=11)
    fig.tight_layout()
    fig.savefig(out/'三方法薄弱母线细化表.png',dpi=180)
    plt.close(fig)
    lines=['# 固定M/D、IPPO、TD-MPC2：相同短路故障比较\n',
        'IPPO：11月1日已完成100800联合步的检查点，冻结确定性actor。TD-MPC2：11月4日每台1次更新的54套模型，冻结规划。',
        '三种方法均使用同一IEEE118物理模型、故障类型、位置、持续时间、观察窗、控制周期及M/D动作边界；两个学习方法统一8维本地输入，时间特征按15秒评价窗归一化。',
        'IPPO训练场景为母线59的10MW轻负荷脉冲；本次评价为三相接地短路。运行中没有追加训练。',
        '\n## 全网初扫\n','|方法|相对固定边界提高|降低|同一下界|达到3秒上限|','|---|---:|---:|---:|---:|']
    for m in ['ippo','tdmpc2']:
        s=stats[m]
        lines.append(f'|{NAMES[m]}|{s["improved"]}|{s["worsened"]}|{s["same"]}|{s["above_limit"]}|')
    lines += ['\n## 同一时长下的失步位置数\n','|故障持续时间 / s|固定|IPPO|TD-MPC2|','|---|---:|---:|---:|']
    for r in outcomes:
        lines.append('|'+str(r['duration'])+'|'+'|'.join(str(len(r[m])) for m in METHODS)+'|')
    lines += ['\n## 相同8处细化\n','|母线|固定M/D / s|IPPO / s|TD-MPC2 / s|','|---|---|---|---|']
    for r in fine_rows:
        lines.append('|'+str(r['bus'])+'|'+'|'.join(interval(r,m) for m in METHODS)+'|')
    (out/'实验结果.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(stats,ensure_ascii=False))


if __name__=='__main__':
    main()
