"""将控制器ID/agent编号和道路几何放在同一张图，另画积压源局部图。"""

import csv
from pathlib import Path
import textwrap
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'notes-2609/assets/topologies'


def main() -> None:
    with (DEST / 'ingolstadt21_controller_ids.csv').open() as stream:
        controllers = list(csv.DictReader(stream))
    net = ET.parse(ROOT / 'packages/SUMO/sumo_rl/nets/RESCO/ingolstadt21/ingolstadt21.net.xml').getroot()
    edges = {edge.attrib['id']: edge for edge in net.findall('edge') if edge.get('function') != 'internal'}
    lines = []
    for edge in edges.values():
        lane = edge.find('lane')
        if lane is not None and lane.get('shape'):
            lines.append([tuple(map(float, point.split(','))) for point in lane.attrib['shape'].split()])
    offsets = [(-55, 8), (-60, 15), (-65, -15), (-80, 40), (-25, 25), (35, -28), (35, 25),
               (22, -25), (15, 18), (-100, -8), (-80, -18), (-55, 22), (20, -25), (-100, 0),
               (20, 24), (22, -32), (20, 15), (-60, 12), (40, 35), (40, -20), (20, -38)]
    fig = plt.figure(figsize=(20, 13))
    ax = fig.add_axes((.04, .08, .59, .85))
    ax.add_collection(LineCollection(lines, colors='#b6c1ca', linewidths=.75))
    for row, offset in zip(controllers, offsets, strict=True):
        x, y = float(row['x']), float(row['y'])
        focus = row['signal_id'] == 'gneJ143'
        color = '#b52c35' if focus else '#245875'
        identity = row['signal_id']
        short = identity if len(identity) < 20 else identity[:16] + '...'
        ax.scatter(x, y, s=95 if focus else 45, color=color, edgecolors='white', zorder=4)
        ax.annotate(f'{row["label"]}  {short}', (x, y), xytext=offset,
                    textcoords='offset points', fontsize=8.5, color=color,
                    bbox=dict(boxstyle='round,pad=.2', facecolor='white', edgecolor=color, alpha=.95),
                    arrowprops=dict(arrowstyle='-', color=color, linewidth=.7), zorder=5)
    ax.autoscale()
    ax.margins(.12)
    ax.set_aspect('equal')
    ax.set(xlabel='SUMO network x (m)', ylabel='SUMO network y (m)')
    ax.grid(alpha=.12)
    legend = fig.add_axes((.65, .07, .34, .86))
    legend.axis('off')
    legend.text(0, 1., 'Map label   Agent   Full SUMO controller ID', fontsize=11, weight='bold')
    y = .96
    for row in controllers:
        text = f'{row["label"]}   agent{int(row["agent_index"]):02}   {row["signal_id"]}'
        wrapped = textwrap.wrap(text, width=57, subsequent_indent='                 ',
                                break_long_words=True, break_on_hyphens=False)
        color = '#b52c35' if row['signal_id'] == 'gneJ143' else '#263743'
        for line in wrapped:
            legend.text(0, y, line, fontsize=9, family='monospace', color=color, va='top')
            y -= .022
        y -= .012
    fig.suptitle('Ingolstadt21 | controller IDs, map labels and training agent indices', fontsize=18)
    fig.text(.05, .025, 'J01-J21 match the earlier map numbers 1-21. Agent indices start at 0. '
             'Red: J16 / agent15 / gneJ143. Layout uses network geometry, not a communication graph.', fontsize=11)
    for extension in ('png', 'svg'):
        fig.savefig(DEST / f'ingolstadt21_named_map.{extension}', dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 8), layout='constrained')
    ax.add_collection(LineCollection(lines, colors='#c8ced3', linewidths=1))
    all_lanes = {lane.attrib['id']: lane for edge in net.findall('edge') for lane in edge.findall('lane')}
    first = True
    for connection in net.findall('connection'):
        if connection.get('tl') != 'gneJ143' or connection.get('from') != '10425609#1':
            continue
        via = all_lanes[connection.attrib['via']]
        shape = [tuple(map(float, point.split(','))) for point in via.attrib['shape'].split()]
        xs, ys = zip(*shape, strict=True)
        ax.plot(xs, ys, color='#d89b42', linewidth=2, linestyle='--',
                label='Internal movement paths served by phase 2' if first else None)
        first = False
    colors = ['#277ba1', '#c12f3c']
    for identity, color in zip(('10425609#0', '10425609#1'), colors, strict=True):
        lane = edges[identity].findall('lane')[1]  # motor-vehicle lane, not the sidewalk
        shape = [tuple(map(float, point.split(','))) for point in lane.attrib['shape'].split()]
        xs, ys = zip(*shape, strict=True)
        ax.plot(xs, ys, color=color, linewidth=5, zorder=4,
                label=f'{identity} | lane length {lane.attrib["length"]} m')
        center = shape[len(shape)//2]
        ax.annotate(f'{identity}\n{lane.attrib["length"]} m', center,
                    xytext=(25, 60 if identity.endswith('#0') else -70), textcoords='offset points',
                    fontsize=12, color=color, arrowprops=dict(arrowstyle='->', color=color),
                    bbox=dict(facecolor='white', edgecolor=color, alpha=.95))
        if identity.endswith('#1'):
            ax.scatter(center[0], center[1], s=300, facecolors='none', edgecolors=color, linewidths=2, zorder=5)
    row = next(row for row in controllers if row['signal_id'] == 'gneJ143')
    x, y = float(row['x']), float(row['y'])
    ax.scatter(x, y, s=120, color='#c12f3c', edgecolors='white', zorder=6)
    ax.annotate('J16 / agent15 / gneJ143', (x, y), xytext=(-120, 80), textcoords='offset points',
                arrowprops=dict(arrowstyle='->', color='#c12f3c'), fontsize=13, color='#c12f3c',
                bbox=dict(facecolor='white', edgecolor='#c12f3c'))
    ax.set(xlim=(x-85, x+145), ylim=(y-75, y+90), xlabel='SUMO network x (m)', ylabel='SUMO network y (m)',
           title='Bottleneck detail: only phase 2 serves links from 10425609#1')
    ax.set_aspect('equal')
    ax.legend(loc='lower left')
    ax.grid(alpha=.15)
    fig.suptitle('230 planned trips -> 6 inserted -> 0 completed -> 224 pending (both IPPO reruns)', fontsize=13)
    for extension in ('png', 'svg'):
        fig.savefig(DEST / f'ingolstadt21_j16_bottleneck.{extension}', dpi=170)
    plt.close(fig)
    print(DEST / 'ingolstadt21_named_map.png')


if __name__ == '__main__':
    main()
