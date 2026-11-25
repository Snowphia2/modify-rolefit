"""Plot local SUMO road geometry and signal controllers without simulation."""

from pathlib import Path
import hashlib
import json
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'notes-2609/assets/topologies'
NETWORKS = ('grid4x4', 'ingolstadt7', 'ingolstadt21', 'cologne8')


def draw(name: str, ax) -> dict:
    source = ROOT / f'packages/SUMO/sumo_rl/nets/RESCO/{name}/{name}.net.xml'
    root = ET.parse(source).getroot()
    junctions = {j.attrib['id']: (float(j.attrib['x']), float(j.attrib['y']))
                 for j in root.findall('junction') if not j.attrib['id'].startswith(':')}
    edges = {e.attrib['id']: e for e in root.findall('edge')
             if e.get('function') != 'internal' and e.get('from') in junctions
             and e.get('to') in junctions}
    lines = []
    for edge in edges.values():
        lane = edge.find('lane')
        shape = lane.get('shape') if lane is not None else None
        lines.append([tuple(map(float, point.split(','))) for point in shape.split()]
                     if shape else [junctions[edge.attrib['from']], junctions[edge.attrib['to']]])
    # A controller may operate multiple junctions. Count unique tl IDs, not phases.
    controllers: dict[str, set[str]] = {t.attrib['id']: set() for t in root.findall('tlLogic')}
    for connection in root.findall('connection'):
        controller = connection.get('tl')
        incoming = edges.get(connection.get('from', ''))
        if controller in controllers and incoming is not None:
            controllers[controller].add(incoming.attrib['to'])
    for identity, nodes in controllers.items():
        if not nodes and identity in junctions:
            nodes.add(identity)
        if not nodes:
            raise ValueError(f'Cannot locate signal controller {identity}')
    ax.add_collection(LineCollection(lines, colors='#a4b2bf', linewidths=.85, zorder=1))
    mapping = []
    for index, (identity, nodes) in enumerate(sorted(controllers.items()), 1):
        coords = [junctions[node] for node in sorted(nodes)]
        x = sum(p[0] for p in coords) / len(coords)
        y = sum(p[1] for p in coords) / len(coords)
        ax.scatter([p[0] for p in coords], [p[1] for p in coords], s=65,
                   color='#e99328', edgecolor='white', linewidth=.7, zorder=3)
        ax.annotate(str(index), (x, y), xytext=(4, 5), textcoords='offset points',
                    fontsize=8, weight='bold', color='#8f4700', zorder=4,
                    bbox=dict(facecolor='white', alpha=.8, edgecolor='none', pad=.3))
        mapping.append(dict(plot_index=index, signal_id=identity,
                            junction_ids=sorted(nodes), position_xy=[x, y]))
    ax.autoscale()
    ax.margins(.07)
    ax.set_aspect('equal')
    ax.set_title(f'{name} | {len(controllers)} signal controllers', fontsize=13)
    ax.set_xlabel('Network x (m)')
    ax.set_ylabel('Network y (m)')
    ax.grid(alpha=.12)
    return dict(network=name, source=str(source.relative_to(ROOT)),
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                signal_count=len(controllers), non_internal_edge_count=len(edges),
                junction_count=len(junctions), controllers=mapping)


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    manifests = []
    for name in NETWORKS:
        fig, ax = plt.subplots(figsize=(10, 9), layout='constrained')
        manifests.append(draw(name, ax))
        fig.suptitle('Road geometry from SUMO net.xml; orange = signal-controlled junction', fontsize=10)
        for extension in ('png', 'svg'):
            fig.savefig(DEST / f'sumo_{name}.{extension}', dpi=180)
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(16, 14), layout='constrained')
    for name, ax in zip(NETWORKS, axes.flat):
        draw(name, ax)
    fig.suptitle('SUMO road networks: actual geometry, independent panel scales\n'
                 'Orange markers = controlled junctions; labels = plot indices (see JSON for signal IDs)',
                 fontsize=15)
    for extension in ('png', 'svg'):
        fig.savefig(DEST / f'sumo_four_networks.{extension}', dpi=180)
    plt.close(fig)
    (DEST / 'sumo_network_manifest.json').write_text(json.dumps(manifests, indent=2))
    print(json.dumps([{k: m[k] for k in ('network', 'signal_count', 'non_internal_edge_count')}
                      for m in manifests], indent=2))


if __name__ == '__main__':
    main()
