"""配对汇总扰动实验：系统车辆时间、入口积压、完成量与扰动恢复曲线。"""

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any, cast
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
import numpy as np

from mmarl_custom.customized_envs.sumo_ingolstadt21.disturbance_experiments import (
    EXPERIMENTS, Experiment, disturbance_end, experiment_specs,
)
from mmarl_custom.customized_envs.sumo_ingolstadt21.exp_config import Ingolstadt21EnvConfig
from mmarl_custom.envs.sumo.disturbances.params import WindowParams

NAMES = {'normal': '无扰动', 'surge': '方向加车', 'slowdown': '道路限速',
         'closure': '单车道关闭', 'simultaneous': '同时多扰动', 'staggered': '错时多扰动'}
MODES = ['ippo', 'persistence', 'fim-ode', 'odeformer']
LABELS = ['原IPPO', '旧值＋规则', 'FIM-ODE＋规则', 'ODEFormer＋规则']
COLORS = ['#52677D', '#D39A44', '#008577', '#875CA8']
METRICS = ['system_vehicle_seconds', 'halting_pending_vehicle_seconds', 'pending_vehicle_seconds',
           'completed', 'end_pending', 'network_halting_mean', 'j16_completed', 'j16_pending',
           'overrides', 'successful_api_calls', 'failed_api_calls']


def read_csv(path: Path) -> list[dict[str, float]]:
    with path.open() as stream:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def recovery_time(rows: list[dict[str, float]], reference: list[dict[str, float]], end: int) -> float | None:
    """扰动结束后，相对同方法无扰动的超额未完成车辆回到容差内并维持120秒。"""
    for i, row in enumerate(rows):
        elapsed = row['time_s']-57600
        if elapsed < end or i+12 > len(rows):
            continue
        recovered = all(
            rows[j]['running']+rows[j]['pending']-reference[j]['running']-reference[j]['pending']
            <= max(10, .1*(reference[j]['running']+reference[j]['pending']))
            for j in range(i, i+12)
        )
        if recovered:
            return elapsed-end
    return None


def analyze(output: Path) -> None:
    protocol = json.loads((output / 'protocol.json').read_text())
    results = []
    for folder in sorted(output.glob('*_seed*')):
        if (folder / 'results.json').exists():
            results.extend(json.loads((folder / 'results.json').read_text()))
    expected = protocol['planned_episodes']
    if len(results) != expected:
        raise ValueError(f'Incomplete study: {len(results)}/{expected}')
    index = {(r['scenario'], r['seed'], r['mode']): r for r in results}
    assert len(index) == expected
    trajectories = {key: read_csv(Path(r['output']) / 'traffic.csv') for key, r in index.items()}
    original = ET.parse(Ingolstadt21EnvConfig().route_file).getroot().findall('trip')
    origins = {t.attrib['id']: t.attrib['from'] for t in original}
    j16_planned = sum(t.attrib['from'] == '10425609#0' and 57600 <= float(t.attrib['depart']) < 61200 for t in original)
    hashes = [r['checkpoint_sha256'] for r in results]
    assert all(h == hashes[0] for h in hashes), 'Checkpoints differ between episodes'
    assert len({r['network_sha256'] for r in results}) == 1
    assert len({r['route_sha256'] for r in results}) == 1
    detailed, paired = [], []
    for key, result in index.items():
        scenario, seed, mode = key
        rows = trajectories[key]
        assert len(rows) == 360 and all(row['time_s'] == 57610+i*10 for i, row in enumerate(rows))
        cfg = json.loads((Path(result['output']) / 'evaluation_config.json').read_text())
        assert cfg['env_cfg']['playbook_specs'] == [asdict(s) for s in experiment_specs(scenario)], 'Scene changed'
        trips = ET.parse(Path(result['output']) / 'tripinfo.xml').getroot().findall('tripinfo')
        source_trips = [t for t in trips if origins.get(t.attrib['id']) == '10425609#0'
                        or t.attrib['id'].startswith('mmarl_disturbance_j16_source_surge_')]
        extra = 120 if scenario in ('surge', 'simultaneous', 'staggered') else 0
        comp = result['compensation']
        record = dict(scenario=scenario, seed=seed, mode=mode,
            system_vehicle_seconds=10*sum(r['running']+r['pending'] for r in rows),
            halting_pending_vehicle_seconds=10*sum(r['network_halting']+r['pending'] for r in rows),
            pending_vehicle_seconds=10*sum(r['pending'] for r in rows),
            completed=result['completed'], end_pending=result['end_pending'], network_halting_mean=result['network_halting_mean'],
            j16_planned=j16_planned+extra,
            j16_completed=sum(float(t.attrib['arrival']) >= 0 for t in source_trips),
            j16_pending=j16_planned+extra-len(source_trips),
            overrides=comp['overrides'], successful_api_calls=comp['successful_api_calls'], failed_api_calls=comp['failed_api_calls'],
            overrides_using_api=comp['overrides_using_api_prediction'],
            recovery_s=None if scenario == 'normal' else recovery_time(rows, trajectories[('normal', seed, mode)], disturbance_end(scenario)),
            collisions=result['collisions'], teleports=result['teleports'], wall_seconds=result['wall_seconds'])
        # 超时/失败未必有api_seconds字段，单列有记录样本数避免伪造全请求时延。
        events = [json.loads(line) for line in (Path(result['output']) / 'compensation_decisions.jsonl').read_text().splitlines()]
        normal_events = [json.loads(line) for line in
                         (Path(index[('normal', seed, mode)]['output']) / 'compensation_decisions.jsonl').read_text().splitlines()]
        schedule = [e['selected_action'] for e in events]
        record['j16_actions_same_as_normal'] = schedule == [e['selected_action'] for e in normal_events]
        differences = [e for e, n in zip(events, normal_events, strict=True) if e['selected_action'] != n['selected_action']]
        record['first_changed_action_elapsed_s'] = differences[0]['time_s']-57600 if differences else None
        record['first_changed_action_status'] = differences[0]['status'] if differences else None
        overrides = [e['time_s']-57600 for e in events if e['override']]
        record['first_override_elapsed_s'] = overrides[0] if overrides else None
        record['override_intervals_s'] = json.dumps(sorted(set(np.diff(overrides).tolist())))
        latencies = [e['api_seconds'] for e in events if 'api_seconds' in e]
        record['api_timed_calls'] = len(latencies)
        record['api_mean_seconds'] = statistics.mean(latencies) if latencies else None
        record['api_max_seconds'] = max(latencies) if latencies else None
        detailed.append(record)
    by_key = {(r['scenario'], r['seed'], r['mode']): r for r in detailed}
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in detailed:
        groups[(r['scenario'], r['mode'])].append(r)
        if r['mode'] == 'ippo':
            continue
        for base in ['ippo', 'persistence']:
            if r['mode'] == base:
                continue
            b = by_key[(r['scenario'], r['seed'], base)]
            normal_base = by_key[('normal', r['seed'], base)]
            normal_method = by_key[('normal', r['seed'], r['mode'])]
            paired.append(dict(scenario=r['scenario'], seed=r['seed'], mode=r['mode'], reference=base,
                system_vehicle_seconds_reduction_pct=100*(b['system_vehicle_seconds']-r['system_vehicle_seconds'])/b['system_vehicle_seconds'],
                additional_vehicle_seconds_saved_vs_normal=(b['system_vehicle_seconds']-r['system_vehicle_seconds'])
                    -(normal_base['system_vehicle_seconds']-normal_method['system_vehicle_seconds']),
                completed_delta=r['completed']-b['completed'], end_pending_delta=r['end_pending']-b['end_pending']))
    aggregate = []
    for (scenario, mode), rows in groups.items():
        r: dict[str, Any] = dict(scenario=scenario, mode=mode, n=len(rows))
        for metric in METRICS:
            values = [row[metric] for row in rows]
            r[metric+'_mean'], r[metric+'_std'] = statistics.mean(values), statistics.stdev(values) if len(values)>1 else 0
        r['recovered_seeds'] = sum(row['recovery_s'] is not None for row in rows) if scenario != 'normal' else None
        aggregate.append(r)
    write_csv(output / 'episode_metrics.csv', detailed)
    write_csv(output / 'aggregate.csv', aggregate)
    write_csv(output / 'paired_differences.csv', paired)
    (output / 'analysis.json').write_text(json.dumps(dict(aggregate=aggregate, episodes=detailed, paired=paired), indent=2))
    font = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    if Path(font).exists():
        fontManager.addfont(font)
        plt.rcParams['font.family'] = FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, scenario in zip(axes.flat, EXPERIMENTS, strict=True):
        if scenario not in protocol['scenarios']:
            ax.set_visible(False)
            continue
        for j, mode in enumerate(MODES):
            values = [r['system_vehicle_seconds']/1e6 for r in groups[(scenario, mode)]]
            ax.bar(j, statistics.mean(values), color=COLORS[j], width=.65,
                   yerr=statistics.stdev(values) if len(values)>1 else 0, capsize=4)
            ax.scatter(np.full(len(values), j), values, s=16, c='black', zorder=3)
        ax.set_title(NAMES[scenario])
        ax.set_xticks(range(4), ['IPPO', '旧值', 'FIM', 'ODE'])
        ax.set_ylabel('系统车辆时间 / 百万车辆秒 ↓')
        ax.set_ylim(bottom=0)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('同一冻结IPPO：扰动场景配对比较（误差线为3仿真种子样本标准差）')
    fig.tight_layout()
    fig.savefig(output / 'system_vehicle_time.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, scenario in zip(axes.flat, EXPERIMENTS, strict=True):
        if scenario not in protocol['scenarios']:
            ax.set_visible(False)
            continue
        for mode, label, color in zip(MODES, LABELS, COLORS, strict=True):
            series = [[r['pending'] for r in trajectories[(scenario, seed, mode)]] for seed in protocol['seeds']]
            ax.plot(np.arange(1, 361)/6, np.mean(series, axis=0), label=label, color=color)
        for spec in experiment_specs(scenario):
            for event in spec.build().get_events():
                p = event.params
                assert isinstance(p, WindowParams)
                ax.axvspan(p.start_s/60, p.end_s/60, alpha=.05, color='orange')
        ax.set(title=NAMES[scenario], xlabel='回合时间 / 分钟', ylabel='网外待入网 / 辆')
        ax.spines[['top', 'right']].set_visible(False)
    axes.flat[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / 'pending_curves.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for ax, mode, label, color in zip(axes, MODES[1:], LABELS[1:], COLORS[1:], strict=True):
        for y, scenario in enumerate(EXPERIMENTS):
            if scenario not in protocol['scenarios']:
                continue
            first_seed = protocol['seeds'][0]
            path = Path(index[(scenario, first_seed, mode)]['output']) / 'compensation_decisions.jsonl'
            events = [json.loads(line) for line in path.read_text().splitlines()]
            times = [(e['time_s']-57600)/60 for e in events if e['override']]
            ax.scatter(times, np.full(len(times), y), color=color, s=15)
            for spec in experiment_specs(cast(Experiment, scenario)):
                for event in spec.build().get_events():
                    p = event.params
                    assert isinstance(p, WindowParams)
                    ax.broken_barh([(p.start_s/60, (p.end_s-p.start_s)/60)], (y-.35, .7),
                                   facecolors='#ED7B00', alpha=.12)
        ax.set(title=label, xlabel='回合时间 / 分钟', xlim=(0, 60))
        ax.set_yticks(range(len(EXPERIMENTS)), [NAMES[s] for s in EXPERIMENTS])
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f'J16动作修正时序｜seed{protocol["seeds"][0]}｜点为修正请求，橙色为扰动窗口')
    fig.tight_layout()
    fig.savefig(output / 'j16_action_timeline.png', dpi=180)
    plt.close(fig)
    agg = {(r['scenario'], r['mode']): r for r in aggregate}
    lines = ['# 冻结IPPO与物理模型预测补偿：扰动实验\n',
        '同一IPPO训练检查点；每组3个配对仿真种子（9001/9002/9003），每回合3600秒。共72回合；'
        '这些种子已用于开发分析，不是全新留出测试，也不是3次独立策略训练。\n',
        '主要指标为10秒端点采样的∑(在网车辆数＋已到时待入网车辆数)×10秒，越低越好；'
        '不是只对完成车辆计算的平均延误。所有模型保持冻结，遥测延迟60秒，仍只补偿J16。\n',
        '| 场景 | 方法 | 系统车辆时间/百万车辆秒 | 相对IPPO降低 | 完成量 | 终点待入网 |\n|---|---|---:|---:|---:|---:|']
    for scenario in EXPERIMENTS:
        if scenario not in protocol['scenarios']:
            continue
        base = agg[(scenario, 'ippo')]['system_vehicle_seconds_mean']
        for mode, label in zip(MODES, LABELS, strict=True):
            a = agg[(scenario, mode)]
            reduction = 100*(base-a['system_vehicle_seconds_mean'])/base
            lines.append(f'| {NAMES[scenario]} | {label} | {a["system_vehicle_seconds_mean"]/1e6:.3f} | {reduction:+.2f}% | '
                         f'{a["completed_mean"]:.1f} | {a["end_pending_mean"]:.1f} |')
    lines += ['\n## 模型相对旧值规则的额外变化\n',
              '| 场景 | 模型 | 系统车辆时间降低 | 完成量变化 | 终点待入网变化 |\n|---|---|---:|---:|---:|']
    for scenario in EXPERIMENTS:
        if scenario not in protocol['scenarios']:
            continue
        base = agg[(scenario, 'persistence')]
        for mode in ['fim-ode', 'odeformer']:
            a = agg[(scenario, mode)]
            lines.append(f'| {NAMES[scenario]} | {mode} | '
                f'{100*(base["system_vehicle_seconds_mean"]-a["system_vehicle_seconds_mean"])/base["system_vehicle_seconds_mean"]:+.2f}% | '
                f'{a["completed_mean"]-base["completed_mean"]:+.1f} | {a["end_pending_mean"]-base["end_pending_mean"]:+.1f} |')
    lines += ['\n## 解释边界\n',
        '- IPPO与补偿组之间同时增加了遥测信息与规则修正；模型相对旧值组才更接近估计器额外收益。',
        '- 单项关闭的是J16相连下游车道；组合组关闭的是另一条道路，组合与单项不能用于严格三因素交互归因。',
        '- 需要比较同方法的无扰动结果，才能区分原有J16饥饿改善与扰动适应收益；不能把全部改善都归因于抗扰动。',
        '- 恢复时间以同种子同方法无扰动轨迹为参考：超额在网＋pending不超过max(10辆,参考值10%)并持续12个采样点；'
        'None表示观测期内未满足，不能当成0。',
        '- 当前规则不感知下游储存空间，不会自动协调多路口；模型不接收动作或事故预告。',
        '- 原始逐回合指标、配对差值和全部API失败/回退计数均保留，不筛除不利种子。',
        '\n检查点、路网与原始需求文件哈希在72回合间一致。新增需求与扰动配置逐组逐方法核对一致。']
    lines += ['\n## 扣除无扰动时既有收益后的变化\n',
              '下表为[(扰动IPPO代价－扰动模型代价)－(正常IPPO代价－正常模型代价)]的配对种子均值；'
              '正值表示该扰动下的绝对收益比无扰动时更大，不能仅据此推断显著性。\n',
              '| 场景 | 模型 | 额外节省车辆秒 |\n|---|---|---:|']
    for scenario in EXPERIMENTS:
        if scenario == 'normal' or scenario not in protocol['scenarios']:
            continue
        for mode in ['fim-ode', 'odeformer']:
            values = [r['additional_vehicle_seconds_saved_vs_normal'] for r in paired
                      if r['scenario'] == scenario and r['mode'] == mode and r['reference'] == 'ippo']
            lines.append(f'| {NAMES[scenario]} | {mode} | {statistics.mean(values):+.0f} |')
    lines += ['\n## 控制器是否根据扰动改变了J16动作序列\n',
              '| 场景 | 方法 | 与同种子无扰动动作序列相同的回合数 |\n|---|---|---:|']
    for scenario in EXPERIMENTS:
        if scenario == 'normal' or scenario not in protocol['scenarios']:
            continue
        for mode, label in zip(MODES, LABELS, strict=True):
            same = sum(r['j16_actions_same_as_normal'] for r in groups[(scenario, mode)])
            lines.append(f'| {NAMES[scenario]} | {label} | {same}/{len(groups[(scenario, mode)])} |')
    model_episodes = [r for r in detailed if r['mode'] in ('fim-ode', 'odeformer') and r['scenario'] != 'normal']
    identical = sum(r['j16_actions_same_as_normal'] for r in model_episodes)
    lines += ['\n## 本轮判断\n',
              f'- {len(model_episodes)}个模型扰动回合中，{identical}个J16动作序列与对应无扰动回合完全相同。'
              '改善不能自动归因于根据扰动变化进行的预测控制；当前阈值规则基本退化为固定周期服务。']
    for mode in ['fim-ode', 'odeformer']:
        wins = sum(agg[(s, mode)]['system_vehicle_seconds_mean'] < agg[(s, 'persistence')]['system_vehicle_seconds_mean']
                   for s in protocol['scenarios'])
        failures = sum(r['failed_api_calls'] for r in detailed if r['mode'] == mode)
        successes = sum(r['successful_api_calls'] for r in detailed if r['mode'] == mode)
        lines.append(f'- {mode}在{wins}/{len(protocol["scenarios"])}组场景的系统车辆时间均值上优于旧值规则；'
                     f'API成功{successes}次、失败{failures}次，失败均保留在结果中。')
    for r in model_episodes:
        if not r['j16_actions_same_as_normal']:
            lines.append(f'- 动作不同的回合：{r["scenario"]}/seed{r["seed"]}/{r["mode"]}，'
                         f'首次差异在第{r["first_changed_action_elapsed_s"]:.0f}秒，'
                         f'当步状态为{r["first_changed_action_status"]}。应核对其是否发生在扰动前，避免误解为扰动响应。')
    lines.append('- 下一步优先加入固定周期放行对照，并让预测能够影响服务时机/时长或候选动作代价；'
                 '当前结果不足以证明复杂物理模型具有稳定的额外抗扰动优势。')
    (output / '实验结果.md').write_text('\n'.join(lines))
    manifest = dict(episodes=len(results), checkpoint_identical=True, scenes_verified=True,
                    files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.glob('*.csv')})
    (output / 'analysis_validation.json').write_text(json.dumps(manifest, indent=2))
    print(output / '实验结果.md')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    analyze(parser.parse_args().output.resolve())
