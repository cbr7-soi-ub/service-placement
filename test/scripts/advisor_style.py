"""Shared presentation layer for advisor-facing experiment figures.

Encoding rules (one rule per data type, applied everywhere):
  * Ordered sequences (load phases, attachment steps): lines with markers.
  * Categorical totals / per-category counts and resource levels: bars from zero.
  * Baseline is always solid; Proposed is always dashed (lines) or hatched with a
    dashed outline (bars), so the two policies are distinguishable without colour.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

BASELINE, PROPOSED = 'Baseline', 'Proposed'
POLICY = {
    BASELINE: {'color': '#2B5F8E', 'ls': '-', 'marker': 'o', 'hatch': None, 'edge': '-'},
    PROPOSED: {'color': '#D8602A', 'ls': (0, (5, 2.5)), 'marker': 's', 'hatch': '///', 'edge': '--'},
}
NODE_COLORS = {'core-5g': '#4C78A8', 'gnb-2': '#F58518', 'gnb-3': '#54A24B', 'gnb1': '#B279A2'}
SERIES_COLORS = ['#4C78A8', '#F58518', '#54A24B', '#E45756', '#72B7B2', '#B279A2']
INK, MUTED, GRID = '#222222', '#666666', '#E3E3E3'

matplotlib.rcParams.update({
    'figure.figsize': (12, 6.4), 'figure.dpi': 100, 'savefig.dpi': 170,
    'font.size': 12, 'axes.titlesize': 13, 'axes.labelsize': 12.5,
    'xtick.labelsize': 11.5, 'ytick.labelsize': 11.5, 'legend.fontsize': 12,
    'axes.edgecolor': '#888888', 'axes.linewidth': 1.0, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .9,
    'axes.axisbelow': True, 'axes.labelcolor': INK, 'text.color': INK,
    'lines.linewidth': 2.4, 'lines.markersize': 8, 'hatch.linewidth': 1.1,
    'axes.formatter.useoffset': False,
})


def figure(title, subtitle=None, panels=1, share_y=False, size=None):
    fig, axes = plt.subplots(1, panels, figsize=size or ((12, 6.4) if panels == 1 else (5.4 * panels + 1, 6.2)),
                             sharey=share_y, constrained_layout=True)
    fig.get_layout_engine().set(rect=(0, .09, 1, .82))
    fig.suptitle(title, x=.012, y=.985, ha='left', fontsize=17, fontweight='bold')
    fig._advisor_has_subtitle = bool(subtitle)
    if subtitle:
        fig.text(.012, .925, subtitle, ha='left', va='top', fontsize=11.5, color=MUTED)
    return fig, axes


def line_pair(ax, x, baseline, proposed, labels=(BASELINE, PROPOSED)):
    for name, values in zip(labels, (baseline, proposed)):
        style = POLICY[name]
        ax.plot(x, values, color=style['color'], ls=style['ls'], marker=style['marker'], label=name,
                markerfacecolor='white' if name == PROPOSED else style['color'], markeredgewidth=2.2,
                markeredgecolor=style['color'])


def bar_pair(ax, x, baseline, proposed, width=.38):
    ax.bar([i - width / 2 for i in x], baseline, width, color=POLICY[BASELINE]['color'],
           edgecolor=POLICY[BASELINE]['color'], label=BASELINE, zorder=3)
    ax.bar([i + width / 2 for i in x], proposed, width, color='white', edgecolor=POLICY[PROPOSED]['color'],
           hatch=POLICY[PROPOSED]['hatch'], linewidth=1.8, linestyle='--', label=PROPOSED, zorder=3)
    ax.set_ylim(bottom=0)


def stacked_pair(ax, x, baseline_stack, proposed_stack, colors, width=.38):
    """baseline_stack/proposed_stack: {segment: [values per x]}; Proposed hatched."""
    for offset, stack, proposed in ((-width / 2, baseline_stack, False), (width / 2, proposed_stack, True)):
        bottom = [0.0] * len(x)
        for name, values in stack.items():
            values = [0 if v is None else v for v in values]
            ax.bar([i + offset for i in x], values, width, bottom=bottom, color=colors[name], zorder=3,
                   edgecolor='white' if not proposed else INK, linewidth=.8,
                   hatch=POLICY[PROPOSED]['hatch'] if proposed else None, alpha=.92)
            bottom = [b + v for b, v in zip(bottom, values)]
    ax.set_ylim(bottom=0)


def policy_legend_handles():
    return [Line2D([0], [0], color=POLICY[BASELINE]['color'], ls='-', lw=2.4, marker='o'),
            Line2D([0], [0], color=POLICY[PROPOSED]['color'], ls=POLICY[PROPOSED]['ls'], lw=2.4, marker='s',
                   markerfacecolor='white', markeredgewidth=2.2)]


def zoom(ax, *series, pad=.14, floor=None):
    values = [v for s in series for v in s if v is not None and v == v]
    low, high = min(values), max(values)
    span = max(high - low, abs(high) * .01, 1e-9)
    bottom = low - pad * span
    if floor is not None:
        bottom = max(floor, bottom)
    ax.set_ylim(bottom, high + pad * span)
    return ax.get_ylim()


def reference_line(ax, value, label):
    low, high = ax.get_ylim()
    if low <= value <= high:
        ax.axhline(value, color='#B22222', lw=1.6, ls=':', zorder=1)
        ax.text(ax.get_xlim()[1], value, f' {label}', va='bottom', ha='right', color='#B22222', fontsize=11)
        return True
    return False


def shade_bands(ax, bands):
    """bands: [(start_index, end_index, label)] drawn behind data with subtle alternating tint."""
    for number, (start, end, label) in enumerate(bands):
        ax.axvspan(start - .5, end + .5, color='#F3F3F3' if number % 2 == 0 else '#FFFFFF', zorder=0, lw=0)
        ax.text((start + end) / 2, .975, label, transform=ax.get_xaxis_transform(), ha='center',
                va='top', fontsize=11, color=MUTED, style='italic')


def finish(fig, output: Path, filename: str, caption: str, legend_handles=None, legend_labels=None, ncol=None):
    handles, labels = legend_handles, legend_labels
    if handles is None:
        handles, labels = [], []
        for ax in fig.axes:
            h, l = ax.get_legend_handles_labels()
            for item, name in zip(h, l):
                if name not in labels:
                    handles.append(item)
                    labels.append(name)
    if handles:
        columns = ncol or min(len(labels), 6)
        y = .865 if getattr(fig, '_advisor_has_subtitle', False) else .91
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, y), ncol=columns,
                   frameon=False, handlelength=2.6, columnspacing=1.6)
    fig.text(.012, .015, caption, ha='left', va='bottom', fontsize=10.5, color=MUTED)
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / filename)
    plt.close(fig)
    return filename
