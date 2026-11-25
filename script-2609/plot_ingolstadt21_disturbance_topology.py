"""真实路网坐标上的扰动与补偿部署图，导出PNG/SVG和位置清单。"""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.font_manager import FontProperties, fontManager
import numpy as np
import sumolib

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs-2609/261104/network_compensation/topology'


def draw(old: bool) -> None:
    net = sumolib.net.readNet(str(ROOT / 'packages/SUMO/sumo_rl/nets/RESCO/ingolstadt21/ingolstadt21.net.xml'))
    nodes = json.loads((ROOT / 'notes-2609/assets/topologies/ingolstadt21_controller_ids.json').read_text())
    fig = plt.figure(figsize=(14, 9))
    ax = fig.add_axes((.02, .08, .70, .82))
    ax.add_collection(LineCollection([e.getShape() for e in net.getEdges()], colors='#CFD6DD', linewidths=.8))
    ax.scatter([n['x'] for n in nodes], [n['y'] for n in nodes], s=110,
               c=['#E58223' if old and n['label']=='J16' else '#008577' if not old else '#7D8B9C' for n in nodes],
               edgecolors='white', linewidths=1.3, zorder=4)
    for n in nodes:
        offset = {'J04': (-28, 12), 'J21': (7, -13), 'J06': (7, -13),
                  'J07': (7, 10), 'J16': (-32, 7), 'J13': (6, -10)}.get(n['label'], (6, 5))
        ax.annotate(n['label'], (n['x'], n['y']), xytext=offset, textcoords='offset points',
                    fontsize=10, weight='bold', color='#17324D', zorder=6,
                    bbox=dict(facecolor='white', edgecolor='none', alpha=.75, pad=.5))
    marks = [
        ('A', '10425609#0', '#CB3B40', '流量突增 → J16', '15–25分钟，额外0.2辆/秒，共120辆'),
        ('B', '201963537#1' if old else '-24693977#1', '#D88C00',
         '道路限速 → J17' if old else '道路限速 → J08', '15–25分钟，限速为原来的20%'),
        ('C', '128361109#1', '#7656AC', '单车道关闭 → J14', '关闭128361109#1_1，15–25分钟'),
    ]
    manifest = []
    for i, (letter, eid, color, title, subtitle) in enumerate(marks):
        edge = net.getEdge(eid)
        shape = np.asarray(edge.getShape())
        mid = shape.mean(axis=0)
        ax.plot(shape[:, 0], shape[:, 1], color=color, lw=5, zorder=5)
        ax.scatter([mid[0]], [mid[1]], s=380, marker='*', color=color, edgecolor='white', zorder=7)
        ax.annotate(letter, mid, xytext=(-25, -25 if letter=='A' else 20), textcoords='offset points',
                    fontsize=16, weight='bold', color=color, zorder=8,
                    arrowprops=dict(arrowstyle='-', color=color, lw=1.5),
                    bbox=dict(facecolor='white', edgecolor=color, boxstyle='round,pad=.2'))
        y = .78-i*.19
        fig.text(.74, y, f'{letter}  {title}', fontsize=16, color=color, weight='bold')
        fig.text(.74, y-.045, eid, fontsize=11, color='#536578')
        fig.text(.74, y-.085, subtitle, fontsize=10.5, color='#536578')
        manifest.append(dict(mark=letter, edge_id=eid, x=float(mid[0]), y=float(mid[1]), description=title))
    ax.autoscale()
    ax.set_aspect('equal')
    ax.axis('off')
    title = '上一轮实际布局：扰动多处，动作补偿仅J16' if old else '全路网拟试验布局：21个路口独立决策'
    fig.text(.04, .945, title, fontsize=22, weight='bold', color='#17324D')
    if old:
        fig.text(.74, .18, '橙色节点：J16补偿\n灰色节点：原IPPO执行', fontsize=14, color='#536578')
        fig.text(.04, .045, '注意：上一轮单独关闭车道组关闭的是B处201963537#1_2；组合组关闭C处。', fontsize=12, color='#536578')
    else:
        fig.text(.74, .18, '绿色节点：拟部署全部21路口\n各路口使用各自的合法输入', fontsize=14, color='#008577')
        fig.text(.04, .045, '错时组：A 15–25分钟，B 20–30分钟，C 25–35分钟；单项和组合保持相同位置。', fontsize=12, color='#536578')
    stem = 'previous_j16_only' if old else 'network_21_local_compensators'
    fig.savefig(OUT / f'{stem}.png', dpi=200, facecolor='white')
    fig.savefig(OUT / f'{stem}.svg', facecolor='white')
    plt.close(fig)
    (OUT / f'{stem}.json').write_text(json.dumps(dict(nodes=nodes, disturbances=manifest, scope='J16' if old else 'all21'), ensure_ascii=False, indent=2))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    font = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    fontManager.addfont(font)
    plt.rcParams['font.family'] = FontProperties(fname=font).get_name()
    draw(True)
    draw(False)
    print(OUT)


if __name__ == '__main__':
    main()
