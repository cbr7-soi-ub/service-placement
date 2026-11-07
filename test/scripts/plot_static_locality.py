#!/usr/bin/env python3
"""Compare identical UE allocations across three fixed serving nodes."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NODES = ('core-5g', 'gnb-2', 'gnb-3')
RATIOS = ('7:1', '6:2', '4:4', '2:6', '1:7')
COLORS = ('#0072B2', '#D55E00', '#009E73')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    root = parser.parse_args().campaign
    data = {}
    for node in NODES:
        data[node] = []
        for i in range(5):
            folder = root / 'phases' / (node.replace('-', '_') + '_p' + str(i))
            events = [json.loads(x) for x in next(folder.glob('phases_*.jsonl')).open()]
            start = next(x for x in events if x['event'] == 'phase_started')
            assert (len(start['gnb2_tuns']), len(start['gnb3_tuns'])) == ((7,1),(6,2),(4,4),(2,6),(1,7))[i]
            data[node].append(json.loads((folder / 'unified_benchmark_summary.json').read_text())['phases'][0])
    plt.rcParams.update({'font.size': 10, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), layout='constrained')
    fields = (('rtt_p90_ms','Response p90, valid responses','ms'), ('ttft_p90_ms','Client TTFT p90, valid responses','ms'),
              ('all_attempt_joint_attainment_pct','Joint SLO attainment, all attempts','%'), ('failed_requests','Failed measured requests','requests'))
    legend_lines = []
    for ax, (field, title, unit) in zip(axes.flat, fields):
        for node, color in zip(NODES, COLORS):
            l, = ax.plot(RATIOS, [r[field] for r in data[node]], marker='o', linewidth=1.8, color=color, label=f"Backend: {node}")
            if len(legend_lines) < len(NODES):
                legend_lines.append(l)
        ax.set(title=title, xlabel='UE allocation gNB2:gNB3 (8 total)', ylabel=unit)
        ax.grid(alpha=.2)
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(bottom=min(ymin, 0) if field == 'failed_requests' else ymin,
                    top=ymax + max(0.1, (ymax - ymin) * 0.12))
    fig.legend(legend_lines, [f"Backend: {n}" for n in NODES],
               loc='outside lower center', ncol=3,
               frameon=True, facecolor='#ffffff', edgecolor='#cbd5e1', framealpha=0.95, fontsize=10.5)
    fig.suptitle('Fixed-one-replica locality controls — 120 seconds per phase')
    out = root / 'plots'; out.mkdir(exist_ok=True)
    for ext in ('svg','png'): fig.savefig(out / ('static-locality.' + ext), dpi=150, bbox_inches='tight')
    (out / 'source-summary.json').write_text(json.dumps(data, indent=2) + '\n')
    print('Wrote static-locality.svg, static-locality.png and source-summary.json')
if __name__ == '__main__': main()
