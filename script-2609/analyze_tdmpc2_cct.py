"""将逐母线扫描绘制为CCT数值热力表与故障位置分布。"""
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
from matplotlib.font_manager import FontProperties, fontManager
import numpy as np
import networkx as nx

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'packages/fast-om'))


def main():
    from vsg_bench.frontier import frontier_summary
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--allow-partial',action='store_true')
    args=p.parse_args()
    groups={}
    for path in args.output.glob('shard*/bus*/*.json'):
        records=json.loads(path.read_text())
        if records and path.stem in {'fixed','tdmpc2'}:
            groups[records[0]['bus'],path.stem]=records
    buses=sorted({bus for bus,method in groups if (bus,'fixed') in groups and (bus,'tdmpc2') in groups})
    if not args.allow_partial and buses!=list(range(1,119)):
        raise ValueError(f'Complete paired buses {len(buses)}/118')
    rows=[]
    for bus in buses:
        row={'bus':bus}
        for method in ['fixed','tdmpc2']:
            records=groups[bus,method]
            summary=frontier_summary([r['duration'] for r in records],[r['survived'] for r in records])
            for key in ['continuous_through_s','first_failure_s','upper_scan_passed','nonmonotonic']:
                row[method+'_'+key]=summary[key]
        a,b=row['fixed_continuous_through_s'],row['tdmpc2_continuous_through_s']
        row['sampled_boundary_change_s']=b-a if a is not None and b is not None else None
        rows.append(row)
    if not rows:
        print('No completed paired buses yet')
        return
    with (args.output/'cct_comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    fontManager.addfont(font)
    plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False})
    fig,axes=plt.subplots(1,3,figsize=(24,9))
    for ax,method,title in zip(axes,['fixed','tdmpc2','difference'],['固定M/D','冻结TD-MPC2','TD-MPC2 − 固定M/D'],strict=True):
        values=np.full((10,12),np.nan)
        for row in rows:
            value=row['sampled_boundary_change_s'] if method=='difference' else row[method+'_continuous_through_s']
            if value is not None:
                values[(row['bus']-1)//12,(row['bus']-1)%12]=value
        limit=max(.2,np.nanmax(np.abs(values))) if method=='difference' else 3.
        image=ax.imshow(values,cmap='RdYlGn' if method=='difference' else 'YlGnBu',vmin=-limit if method=='difference' else 0,vmax=limit)
        for row in rows:
            index=row['bus']-1
            value=values[index//12,index%12]
            censored=method!='difference' and row[method+'_upper_scan_passed']
            label='—' if not np.isfinite(value) else ('≥' if censored else '')+f'{value:+.1f}' if method=='difference' else ('≥' if censored else '')+f'{value:.1f}'
            ax.text(index%12,index//12,f'{row["bus"]}\n{label}',ha='center',va='center',fontsize=8,
                    color='white' if np.isfinite(value) and method!='difference' and value>1.7 else '#17324D')
        ax.set_title(title,fontsize=18,pad=12)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(image,ax=ax,shrink=.7,label='秒')
    fig.suptitle(f'IEEE118逐母线故障容忍边界｜已完成配对 {len(buses)}/118\n格内：故障母线编号／首个失败之前的连续通过时长；≥表示达到扫描上限',fontsize=19)
    fig.tight_layout(rect=(0,0,1,.9))
    fig.savefig(args.output/'CCT数值热力表.png',dpi=180)
    fig.savefig(args.output/'CCT数值热力表.svg')
    plt.close(fig)
    from openmodelica_vsg.ieee118.network import load_case
    case=load_case()
    graph=nx.Graph()
    graph.add_nodes_from(range(1,119))
    graph.add_edges_from((int(branch[0]),int(branch[1])) for branch in case['branch'])
    pos=nx.spring_layout(graph,seed=118,iterations=250,weight=None)
    by_bus={r['bus']:r for r in rows}
    labels=sorted(buses,key=lambda b: (by_bus[b]['fixed_continuous_through_s'] or 0,b))[:10]
    labels=sorted(set(labels)|{r['bus'] for r in rows if r['sampled_boundary_change_s']})
    fig,axes=plt.subplots(1,3,figsize=(21,8))
    for ax,method,title in zip(axes,['fixed','tdmpc2','difference'],['固定M/D','冻结TD-MPC2','TD-MPC2 − 固定M/D'],strict=True):
        nx.draw_networkx_edges(graph,pos,ax=ax,edge_color='#BEC8D0',width=.65)
        if method=='difference':
            values=[by_bus[b]['sampled_boundary_change_s'] or 0 for b in buses]
            limit=max(.2,max(abs(v) for v in values))
            low,high=-limit,limit
        else:
            values=[by_bus[b][method+'_continuous_through_s'] or 0 for b in buses]
            low,high=0,3
        nx.draw_networkx_nodes(graph,pos,ax=ax,nodelist=[b for b in range(1,119) if b not in buses],node_color='#E7EBEF',node_size=45)
        artist=nx.draw_networkx_nodes(graph,pos,ax=ax,nodelist=buses,node_color=values,cmap=plt.get_cmap('RdYlGn'),
                                      vmin=low,vmax=high,node_size=65,linewidths=.4,edgecolors='white')
        nx.draw_networkx_labels(graph,pos,ax=ax,labels={b:str(b) for b in labels},font_size=8)
        ax.set_title(title,fontsize=17)
        ax.set_axis_off()
        fig.colorbar(artist,ax=ax,shrink=.6,label='网格通过下界 / 秒' if method!='difference' else '下界差值 / 秒')
    fig.suptitle(f'IEEE118故障位置的容忍边界｜配对完成{len(buses)}/118\n相同拓扑示意布局，非地理位置；标注固定基准较薄弱位置及边界改变位置',fontsize=17)
    fig.tight_layout(rect=(0,0,1,.88))
    fig.savefig(args.output/'CCT拓扑分布.png',dpi=180)
    fig.savefig(args.output/'CCT拓扑分布.svg')
    plt.close(fig)
    durations=[r['duration'] for r in groups[buses[0],'fixed']]
    fig,axes=plt.subplots(2,1,figsize=(22,6),sharex=True)
    for ax,method,title in zip(axes,['fixed','tdmpc2'],['固定M/D','冻结TD-MPC2'],strict=True):
        matrix=np.full((len(durations),118),np.nan)
        for bus in buses:
            matrix[:,bus-1]=[int(r['survived']) for r in groups[bus,method]]
        ax.imshow(matrix,aspect='auto',origin='lower',cmap=ListedColormap(['#D86650','#48A99A']),vmin=0,vmax=1)
        ax.set_yticks(range(len(durations)),[str(d) for d in durations])
        ax.set_ylabel('故障持续时间 / 秒')
        ax.set_title(title)
    axes[-1].set_xticks(np.arange(0,118,5),np.arange(1,119,5))
    axes[-1].set_xlabel('施加故障的母线编号（绿色：观察窗内保持同步；红色：失败）')
    fig.tight_layout()
    fig.savefig(args.output/'各故障时长的失步位置.png',dpi=180)
    plt.close(fig)
    differences=[r['sampled_boundary_change_s'] for r in rows if r['sampled_boundary_change_s'] is not None]
    stats=dict(paired_buses=len(buses),improved=sum(d>0 for d in differences),worsened=sum(d<0 for d in differences),
        same_grid_boundary=sum(d==0 for d in differences),
        both_above_scan_limit=sum(r['fixed_upper_scan_passed'] and r['tdmpc2_upper_scan_passed'] for r in rows),
        nonmonotonic=[{'bus':r['bus'],'method':m} for r in rows for m in ['fixed','tdmpc2'] if r[m+'_nonmonotonic']],
        duration_outcomes=[dict(duration=d,**{m+'_failed_buses':[b for b in buses if not groups[b,m][i]['survived']] for m in ['fixed','tdmpc2']}) for i,d in enumerate(durations)])
    (args.output/'analysis.json').write_text(json.dumps(stats,indent=2))
    lines=['# IEEE118逐母线短路扫描',f'\n已完成配对母线：{len(buses)}/118。',
           f'\n当前扫描网格上，边界提高{stats["improved"]}处、降低{stats["worsened"]}处、相同{stats["same_grid_boundary"]}处。',
           f'其中两组均达到扫描上限的母线有{stats["both_above_scan_limit"]}处，这些位置暂未测得实际边界。',
           '\n固定基准为原始逐机M/D。TD-MPC2使用11月4日每台仅更新一次的54套冻结检查点，扫描中不学习。',
           '\n三相接地短路，1秒施加，扫描0、0.2、0.4、0.6、0.8、1.2、2、3秒；统一观察至15秒。失步判据为相对初态的展开相角位移极差达到2π。实际分相电流过零切除时间另存。',
           '\n热力表数值为首个失败前的连续通过时长；精确边界位于该值与首个失败时长之间。达到3秒仍通过标为≥3秒；发生非单调现象时保留全部通过／失败记录。',
           '\n两张主图分别显示故障位置的边界和失步区域。逐回合NPZ记录54台机组轨迹，可进一步分析故障后的空间传播。',
           '\n|故障母线|固定通过下界 / s|固定首失败 / s|TD通过下界 / s|TD首失败 / s|网格下界变化 / s|',
           '|---|---:|---:|---:|---:|---:|']
    for row in rows:
        fields=[row[k] for k in ['bus','fixed_continuous_through_s','fixed_first_failure_s','tdmpc2_continuous_through_s','tdmpc2_first_failure_s','sampled_boundary_change_s']]
        lines.append('|'+ '|'.join('—' if value is None else str(round(value,4)) for value in fields)+'|')
    (args.output/'实验结果.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in stats.items() if k!='duration_outcomes'},ensure_ascii=False))


if __name__=='__main__':
    main()
