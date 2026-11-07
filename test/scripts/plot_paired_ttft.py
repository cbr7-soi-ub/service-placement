#!/usr/bin/env python3
"""Plot paired P50 and P90 TTFT comparing Baseline vs Proposed in a clean two-panel figure."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LABELS_8_5 = ["P0 7:1", "P1 6:2", "P2 4:4", "P3 2:6", "P4 1:7"]
LABELS_16_5 = ["P0 14:2", "P1 12:4", "P2 8:8", "P3 4:12", "P4 2:14"]
LABELS_16_7 = ["P0 14:2", "P1 12:4", "P2 10:6", "P3 8:8", "P4 6:10", "P5 4:12", "P6 2:14"]
LABELS = LABELS_8_5
COLORS = {"baseline": "#0072B2", "proposed": "#D55E00"}
MARKERS = {"baseline": "o", "proposed": "s"}

def save(fig, output, name):
    for ext in ("svg", "png"):
        fig.savefig(output / f"{name}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign', type=Path, required=True, help="Path to experiment campaign directory")
    a = p.parse_args()

    summary_file = a.campaign / 'plots' / 'source-summary.json'
    if not summary_file.exists():
        raise FileNotFoundError(f"Missing summary file: {summary_file}")
    data = json.loads(summary_file.read_text())['summaries']
    n_phases = len(data['baseline'])
    global LABELS
    if n_phases == 7:
        LABELS = LABELS_16_7
    elif any(p.get('workload_ue') == 16 for p in data.get('baseline', [])):
        LABELS = LABELS_16_5
    else:
        LABELS = LABELS_8_5
    plt.rcParams.update({'svg.fonttype': 'none', 'font.size': 11})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.8), layout='constrained', sharey=True)

    # Extract P50 and P90 values
    b_p50 = [p['ttft_p50_ms'] for p in data['baseline']]
    p_p50 = [p['ttft_p50_ms'] for p in data['proposed']]

    b_p90 = [p['ttft_p90_ms'] for p in data['baseline']]
    p_p90 = [p['ttft_p90_ms'] for p in data['proposed']]

    # Determine policy labels based on campaign directory name or preflight
    camp_str = str(a.campaign).lower()
    if "static_gnb2" in camp_str or "16ue" in camp_str:
        b_name = "Baseline (Static gnb-2)"
        p_name = "Proposed (Mobility Controller)"
    elif "tc20" in camp_str:
        b_name = "Baseline (Default Scheduler)"
        p_name = "Proposed (Mobility Controller)"
    else:
        b_name = "Baseline"
        p_name = "Proposed"

    # Panel 1: P50 (Median)
    l_b, = ax1.plot(range(n_phases), b_p50, linestyle='--', marker=MARKERS['baseline'], color=COLORS['baseline'],
                    linewidth=2.0, markersize=7, label=b_name)
    l_p, = ax1.plot(range(n_phases), p_p50, linestyle='-', marker=MARKERS['proposed'], color=COLORS['proposed'],
                    linewidth=2.2, markersize=7, label=p_name)

    ax1.set(title='Client TTFT P50 (Median)',
            ylabel='Client TTFT (ms)',
            xlabel='Traffic Allocation Phase (gNB2 : gNB3)',
            xticks=range(n_phases),
            xticklabels=LABELS)
    ax1.grid(True, linestyle='--', alpha=0.25)

    # Panel 2: P90 (Tail)
    ax2.plot(range(n_phases), b_p90, linestyle='--', marker=MARKERS['baseline'], color=COLORS['baseline'],
             linewidth=2.0, markersize=7, label=b_name)
    ax2.plot(range(n_phases), p_p90, linestyle='-', marker=MARKERS['proposed'], color=COLORS['proposed'],
             linewidth=2.2, markersize=7, label=p_name)

    ax2.set(title='Client TTFT P90 (Tail)',
            ylabel='Client TTFT (ms)',
            xlabel='Traffic Allocation Phase (gNB2 : gNB3)',
            xticks=range(n_phases),
            xticklabels=LABELS)
    ax2.grid(True, linestyle='--', alpha=0.25)

    # Ensure headroom so lines do not crowd the top border
    all_vals = b_p50 + p_p50 + b_p90 + p_p90
    y_min, y_max = min(all_vals), max(all_vals)
    ax1.set_ylim(bottom=max(0, y_min - 8), top=y_max + 14)

    # Reserve legend space outside data axes at bottom to guarantee ZERO overlap with curves or titles
    fig.legend([l_b, l_p], [f"{b_name} — Dashed", f"{p_name} — Solid"],
               loc='outside lower center', ncol=2,
               frameon=True, facecolor='#ffffff', edgecolor='#cbd5e1', framealpha=0.95, fontsize=11)

    fig.suptitle('Paired Policy Comparison: Client Time-To-First-Token (P50 and P90)\nBaseline (Dashed) vs Proposed (Solid) | +40ms Remote Cross-Node Delay',
                 fontsize=12)
    out = a.campaign / 'plots'
    save(fig, out, 'paired-ttft-p50-p90-two-panel')
    print(f"Saved paired-ttft-p50-p90-two-panel.svg and .png in {out}")

if __name__ == '__main__':
    main()
