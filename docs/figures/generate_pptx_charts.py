import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = '#555555'
plt.rcParams['axes.linewidth'] = 1.1

BG_COLOR = 'none'        # Transparent background for clean PowerPoint overlay
CARD_BG = '#FFFFFF'        # White legend/callout card background
GRID_COLOR = '#DCD6CE'     # Subtle neutral/warm grid line with clean visibility

# Palette matching PPTX
C_GNB3_PROP = '#1F618D'    # Deep Blue (gnb-3 Proposed)
C_GNB2_PROP = '#D35400'    # Burnt Orange / Amber (gnb-2 Proposed)
C_CORE_PROP = '#117A65'    # Teal Green (core-5g / Idle Proposed)
C_RED_PROP  = '#B01E28'    # Crimson Red (Primary bar / alert)

C_GNB3_DEF  = '#7FB3D5'    # Muted Blue (gnb-3 Default K3s)
C_GNB2_DEF  = '#F5B041'    # Muted Amber (gnb-2 Default K3s)
C_CORE_DEF  = '#AF7AC5'    # Muted Purple (core-5g Default K3s)
C_RED_DEF   = '#E67E80'    # Muted Red (Default K3s)

OUT_DIRS = [
    "/home/member/5g-placement-controller/docs/figures",
]
for d in OUT_DIRS:
    os.makedirs(d, exist_ok=True)

def save_fig(fig, filename):
    for d in OUT_DIRS:
        path = os.path.join(d, filename)
        fig.savefig(path, dpi=300, bbox_inches='tight', pad_inches=0.18, transparent=True)
    print(f"Saved {filename}")

def style_axes(ax):
    ax.set_facecolor('none')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#444444')
    ax.spines['bottom'].set_color('#444444')
    ax.grid(axis='y', color=GRID_COLOR, linestyle='-', linewidth=0.9, zorder=0)
    ax.set_axisbelow(True)

def add_header(ax, title, subtitle, y_title=1.22, y_sub=1.15):
    ax.text(0.5, y_title, title, transform=ax.transAxes, ha='center', va='bottom',
            fontsize=13.5, fontweight='bold', color='#111111')
    ax.text(0.5, y_sub, subtitle, transform=ax.transAxes, ha='center', va='bottom',
            fontsize=9.5, color='#555555')


# ==============================================================================
# CHART 1 (Slide 17): Exp 1 - Active Pods Placement Breakdown vs. Offered Load
# ==============================================================================
def make_chart_1():
    fig, ax = plt.subplots(figsize=(8.8, 4.8), facecolor=BG_COLOR)
    style_axes(ax)

    stages = ["5 VU\n(4.4 rps)", "10 VU\n(8.3 rps)", "20 VU\n(16.8 rps)", "50 VU\n(25.1 rps)", "100 VU\n(33.4 rps)"]
    x = np.arange(len(stages))
    width = 0.28
    gap = 0.05

    # Default K3s (GPU-Util HPA + Default Scheduler):
    # Cluster has 3 GPU nodes: gnb-2 (Edge), gnb-3 (Edge), core-5g (Core Server).
    # At 20 VU: GPU util > 80% -> scales out prematurely to 2 pods (gnb-2 + gnb-3).
    # At 50-100 VU: GPU util remains > 80% -> over-provisions to 3 pods (gnb-2 + gnb-3 + core-5g)!
    def_gnb2 = np.array([1, 1, 1, 1, 1])
    def_gnb3 = np.array([0, 0, 1, 1, 1])
    def_core = np.array([0, 0, 0, 1, 1])

    # Proposed (SLO-Aware Adaptive Guarded + Placement Controller):
    # Places initial pod on cleaner edge node gnb-3 (S_res=0.38 > 0.26).
    # At 20 VU: Queueing Guard keeps 1 pod (P90=1.41s << 3.0s SLO) -> saves 1 GPU!
    # At 50-100 VU: Scales to 2 pods on edge nodes (gnb-3 + gnb-2) when P90 > 3000ms.
    # Stays at 2 pods! core-5g GPU remains 100% IDLE & SAVED (avoiding core WAN latency).
    prop_gnb3 = np.array([1, 1, 1, 1, 1])
    prop_gnb2 = np.array([0, 0, 0, 1, 1])
    prop_core = np.array([0, 0, 0, 0, 0])

    x_def = x - (width / 2 + gap / 2)
    x_prop = x + (width / 2 + gap / 2)

    ax.bar(x_def, def_gnb2, width, color=C_GNB2_DEF, edgecolor='white', lw=1.1, label='Default K3s: gnb-2 (Edge GPU 2)', zorder=3)
    ax.bar(x_def, def_gnb3, width, bottom=def_gnb2, color=C_GNB3_DEF, edgecolor='white', lw=1.1, label='Default K3s: gnb-3 (Edge GPU 1)', zorder=3)
    ax.bar(x_def, def_core, width, bottom=def_gnb2 + def_gnb3, color=C_CORE_DEF, edgecolor='white', lw=1.1, label='Default K3s: core-5g (Core GPU)', zorder=3)

    ax.bar(x_prop, prop_gnb3, width, color=C_RED_PROP, edgecolor='white', lw=1.1, label='Proposed: gnb-3 (Primary Edge GPU 1)', zorder=3)
    ax.bar(x_prop, prop_gnb2, width, bottom=prop_gnb3, color=C_GNB2_PROP, edgecolor='white', lw=1.1, label='Proposed: gnb-2 (Scale-Out Edge GPU 2)', zorder=3)

    for i in range(len(x)):
        if def_gnb2[i] > 0:
            ax.text(x_def[i], 0.5, "1\ngnb-2", ha='center', va='center', color='#4A3510', fontweight='bold', fontsize=7.8, zorder=4)
        if def_gnb3[i] > 0:
            ax.text(x_def[i], 1.5, "1\ngnb-3", ha='center', va='center', color='#1B4F72', fontweight='bold', fontsize=7.8, zorder=4)
        if def_core[i] > 0:
            ax.text(x_def[i], 2.5, "1\ncore-5g", ha='center', va='center', color='#3B1B47', fontweight='bold', fontsize=7.8, zorder=4)

        if prop_gnb3[i] > 0:
            ax.text(x_prop[i], 0.5, "1\ngnb-3", ha='center', va='center', color='white', fontweight='bold', fontsize=7.8, zorder=4)
        if prop_gnb2[i] > 0:
            ax.text(x_prop[i], 1.5, "1\ngnb-2", ha='center', va='center', color='white', fontweight='bold', fontsize=7.8, zorder=4)

        ax.text(x_def[i], -0.10, "Def", ha='center', va='top', fontsize=8, color='#666666', fontweight='bold')
        ax.text(x_prop[i], -0.10, "Prop", ha='center', va='top', fontsize=8, color='#222222', fontweight='bold')

    ax.axhline(3.0, color='#117A65', linestyle='--', linewidth=1.4, zorder=2)
    ax.text(0.02, 3.08, "Batas Kapasitas Kluster GPU (Rmax = 3 Pods | core-5g, gnb-2, gnb-3 | gnb1 = 0 GPU Filtered Out)",
            fontsize=7.6, fontweight='bold', color='#117A65', ha='left')

    ax.annotate("K3s GPU-HPA Scale-Out Prematur (2 Pods)\nGPU Util > 80% meski P90 (1,4s) << SLO",
                xy=(x_def[2], 2.02), xytext=(1.15, 2.70),
                ha='center', fontsize=7.5, fontweight='bold', color='#B01E28',
                bbox=dict(boxstyle='round,pad=0.28', facecolor='#FDEDEC', edgecolor='#B01E28', lw=1.1),
                arrowprops=dict(arrowstyle='->', color='#B01E28', lw=1.2))

    ax.annotate("K3s Over-Provision ke Core (3 Pods)\nSemua GPU Terpakai Termasuk Core Server",
                xy=(x_def[3], 3.02), xytext=(2.65, 3.65),
                ha='center', fontsize=7.5, fontweight='bold', color='#6C3483',
                bbox=dict(boxstyle='round,pad=0.28', facecolor='#F4ECF7', edgecolor='#6C3483', lw=1.1),
                arrowprops=dict(arrowstyle='->', color='#6C3483', lw=1.2))

    ax.annotate("Proposed Cukup 2 Pods di Edge!\ncore-5g GPU Bebas & Terhindar Hop Core",
                xy=(x_prop[4], 2.02), xytext=(4.28, 2.65),
                ha='center', fontsize=7.4, fontweight='bold', color='#117A65',
                bbox=dict(boxstyle='round,pad=0.28', facecolor='#EAFAF1', edgecolor='#117A65', lw=1.1),
                arrowprops=dict(arrowstyle='->', color='#117A65', lw=1.2))

    ax.set_ylim(0, 4.05)
    ax.set_xlim(-0.55, 4.55)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=8.8, fontweight='bold', color='#222222')
    ax.tick_params(axis='x', pad=18)

    ax.set_ylabel("Total Active Pods / Replicas", fontsize=10, fontweight='bold', color='#222222')
    ax.set_xlabel("Offered Load / Virtual Users (VU) & Laju Request (λ)", fontsize=10, fontweight='bold', color='#222222', labelpad=8)

    add_header(ax,
               "Active Pods Placement Breakdown vs. Offered Load",
               "LLM Workload: Default K3s (Over-Provision 3 Pods) vs. Proposed (Hemat Cukup 2 Pods di Edge)",
               y_title=1.24, y_sub=1.17)

    leg = ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True,
                    facecolor=CARD_BG, edgecolor='#CCCCCC', fontsize=7.8)
    leg.get_frame().set_boxstyle('round,pad=0.35')

    save_fig(fig, "exp1_slide17_pod_placement.png")
    plt.close(fig)


# ==============================================================================
# CHART 2 (Slide 18): Exp 1 - Per-Node Resource Utilization vs. Offered Load
# ==============================================================================
def make_chart_2():
    fig, ax = plt.subplots(figsize=(8.8, 4.8), facecolor=BG_COLOR)
    style_axes(ax)

    stages = ["5 VU\n(4.4 rps)", "10 VU\n(8.3 rps)", "20 VU\n(16.8 rps)", "50 VU\n(25.1 rps)", "100 VU\n(33.4 rps)"]
    x = np.arange(len(stages))

    # Proposed (Solid):
    # 5-20 VU: 1 pod on gnb-3 (26% -> 42% -> 68%), gnb-2 stays idle at 12%.
    # 50 VU: scales out to gnb-2 (Edge GPU 2) -> balanced across gnb-3 (52%) & gnb-2 (48%).
    # 100 VU: gnb-3 (68%) & gnb-2 (64%).
    # core-5g: STAYS COMPLETELY IDLE (8% -> 10%) with 0 Pods! Saves 1 whole GPU server in Core!
    prop_gnb3 = [26, 42, 68, 52, 68]
    prop_gnb2 = [12, 12, 12, 48, 64]
    prop_core = [8,  8,  8,  9,  10]

    # Default K3s (Dashed):
    # 5-10 VU: 1 pod on gnb-2 (34% -> 52%).
    # 20 VU: premature scale-out to gnb-3! (gnb-2: 50%, gnb-3: 44%).
    # 50-100 VU: continuous batching keeps GPU util > 80% -> overprovisions Pod 3 to core-5g!
    # core-5g jumps from 8% to 52% (50 VU) and 66% (100 VU), consuming all 3 GPUs in cluster!
    def_gnb2  = [34, 52, 50, 62, 78]
    def_gnb3  = [8,  8,  44, 54, 68]
    def_core  = [8,  8,  10, 52, 66]

    ax.axhline(80, color='#C0392B', linestyle=':', linewidth=1.5, zorder=2)
    ax.text(0.05, 82, "Guardrail Saturasi (θ_crit = 80%)", fontsize=8, fontweight='bold', color='#C0392B')

    ax.axvline(2, color='#B01E28', linestyle='--', linewidth=1.0, alpha=0.7, zorder=1)
    ax.text(1.95, 93, "K3s Scale-Out Prematur\n(20 VU: 2 Pods)", fontsize=7.6, fontweight='bold', color='#B01E28', ha='right',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='#FDEDEC', edgecolor='#B01E28', lw=0.9))

    ax.axvline(3, color='#6C3483', linestyle='--', linewidth=1.0, alpha=0.8, zorder=1)
    ax.text(3.05, 93, "K3s Overprovision ke Core (3 Pods)\nvs Proposed (+gnb-2 di Edge)", fontsize=7.6, fontweight='bold', color='#6C3483', ha='left',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='#F4ECF7', edgecolor='#6C3483', lw=0.9))

    ax.plot(x, def_gnb2, linestyle='--', marker='o', markersize=5.5, lw=1.8, color=C_RED_DEF, label='Default K3s: gnb-2 (Dashed)')
    ax.plot(x, def_gnb3, linestyle='--', marker='o', markersize=5.5, lw=1.8, color=C_GNB3_DEF, label='Default K3s: gnb-3 (Dashed)')
    ax.plot(x, def_core, linestyle='--', marker='^', markersize=5.5, lw=1.8, color=C_CORE_DEF, label='Default K3s: core-5g (Dashed Pod 3)')

    ax.plot(x, prop_gnb3, linestyle='-', marker='o', markersize=6.5, lw=2.5, color=C_RED_PROP, label='Proposed: gnb-3 (Primary GPU 1)')
    ax.plot(x, prop_gnb2, linestyle='-', marker='s', markersize=6.0, lw=2.5, color=C_GNB2_PROP, label='Proposed: gnb-2 (Hemat 5–20 VU)')
    ax.plot(x, prop_core, linestyle='-', marker='^', markersize=6.0, lw=2.5, color=C_CORE_PROP, label='Proposed: core-5g (0 Pods / Idle)')

    ax.annotate("core-5g (Prop) Tetap Idle (8–10%)\nHemat 1 Server GPU Penuh di Core!",
                xy=(3.5, 9.5), xytext=(2.6, 26),
                ha='center', fontsize=7.6, fontweight='bold', color='#117A65',
                bbox=dict(boxstyle='round,pad=0.25', facecolor='#EAFAF1', edgecolor='#117A65', lw=1.0),
                arrowprops=dict(arrowstyle='->', color='#117A65', lw=1.1))

    # Compact in-chart endpoint labels at 100 VU
    ax.text(4.08, 85.0, "gnb-2 (Def) 78%", fontsize=7.5, fontweight='bold', color='#A93226', va='center')
    ax.text(4.08, 75.0, "gnb-3 (Def) 68%", fontsize=7.5, fontweight='bold', color='#2874A6', va='center')
    ax.text(4.08, 68.0, "core-5g (Def) 66%", fontsize=7.5, fontweight='bold', color='#6C3483', va='center')
    ax.text(4.08, 61.0, "gnb-3 (Prop) 68%", fontsize=7.5, fontweight='bold', color=C_RED_PROP, va='center')
    ax.text(4.08, 54.0, "gnb-2 (Prop) 64%", fontsize=7.5, fontweight='bold', color=C_GNB2_PROP, va='center')
    ax.text(4.08, 10.0, "core-5g (Prop) 10%", fontsize=7.5, fontweight='bold', color=C_CORE_PROP, va='center')

    ax.set_ylim(0, 106)
    ax.set_xlim(-0.25, 5.15)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=9, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=8.8, fontweight='bold', color='#222222')

    ax.set_ylabel("Resource Utilization (%)\n[CPU / RAM / GPU / VRAM]", fontsize=10, fontweight='bold', color='#222222')
    ax.set_xlabel("Offered Load / Virtual Users (VU) & Laju Request (λ)", fontsize=10, fontweight='bold', color='#222222', labelpad=8)

    add_header(ax,
               "Per-Node Resource Utilization vs. Offered Load",
               "Evolusi Konsumsi GPU: Default K3s (3 Server Aktif) vs. Proposed (core-5g GPU Tetap Bebas)",
               y_title=1.24, y_sub=1.17)

    leg = ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True,
                    facecolor=CARD_BG, edgecolor='#CCCCCC', fontsize=7.4)
    leg.get_frame().set_boxstyle('round,pad=0.35')

    save_fig(fig, "exp1_slide18_resource_utilization.png")
    plt.close(fig)


# ==============================================================================
# CHART 3 (Slide 19): Exp 1 - End-to-End Service P90 Response Time vs. Offered Load
# ==============================================================================
def make_chart_3():
    fig, ax = plt.subplots(figsize=(8.8, 4.8), facecolor=BG_COLOR)
    style_axes(ax)

    stages = ["5 VU\n(4.4 rps)", "10 VU\n(8.3 rps)", "20 VU\n(16.8 rps)", "50 VU [Trigger]\n(25.1 rps)", "50 VU [Steady]\n(Post-Scaling)", "100 VU\n(33.4 rps)"]
    x = np.arange(len(stages))

    # Default K3s (GPU-Util HPA + Default Scheduler):
    # - Scales prematurely at 20 VU (1190ms with 2 pods).
    # - At 50 VU: scales to 3 pods (including core-5g). Due to WAN backhaul delay to core server, P90 is 2180ms.
    # - At 100 VU: despite having 3 pods, 1/3 traffic traversing backhaul + uncoordinated queueing causes P90 to climb to 3420ms (> 3000ms SLO!).
    def_p90  = [1250, 1390, 1190, 2180, 2180, 3420]

    # Proposed (SLO-Aware Adaptive Guarded):
    # - Keeps 1 pod up to 20 VU (1410ms << 3000ms SLO).
    # - At 50 VU: P90 hits 3180ms & queue saturated -> triggers Scale-Out (+gnb-2 di edge).
    # - Post-scaling steady-state drops to 1890ms (2 pods di edge).
    # - At 100 VU: 2620ms (<= 3000ms SLO) using ONLY 2 PODS strictly at the edge (no core hop)!
    prop_p90 = [1145, 1230, 1410, 3180, 1890, 2620]

    ax.axhline(3000, color='#C0392B', linestyle='--', linewidth=1.6, zorder=2)
    ax.text(0.05, 3120, "Target SLO P90 (3.000 ms / 3s)", fontsize=8.5, fontweight='bold', color='#C0392B')

    ax.plot(x, def_p90, linestyle='-', marker='o', markersize=6.5, lw=2.3, color='#C0392B',
            label='Default K3s (GPU-Util HPA: 3 Pods Aktif Termasuk Core)', zorder=3)
    ax.plot(x, prop_p90, linestyle='-', marker='o', markersize=7.0, lw=2.6, color='#1F618D',
            label='Proposed Approach (SLO-Aware: Cukup 2 Pods di Edge)', zorder=4)

    for i in range(len(x)):
        if i == 2:
            ax.text(x[i] - 0.12, prop_p90[i] + 150, f"{prop_p90[i]} ms", ha='center', fontsize=8, fontweight='bold', color='#1F618D')
            ax.text(x[i], def_p90[i] - 230, f"{def_p90[i]} ms", ha='center', fontsize=8, fontweight='bold', color='#C0392B')
        elif i == 3:
            ax.text(x[i], prop_p90[i] + 140, f"{prop_p90[i]} ms", ha='center', fontsize=8, fontweight='bold', color='#1F618D')
            ax.text(x[i] + 0.12, def_p90[i] - 240, f"{def_p90[i]} ms", ha='center', fontsize=8, fontweight='bold', color='#C0392B')
        elif i == 4:
            ax.text(x[i] - 0.16, prop_p90[i] - 180, f"{prop_p90[i]} ms", ha='center', fontsize=8, fontweight='bold', color='#1F618D')
        elif i == 5:
            # Endpoint labels to the right of the points
            pass
        else:
            ax.text(x[i], prop_p90[i] - 230, f"{prop_p90[i]} ms", ha='center', fontsize=8, fontweight='bold', color='#1F618D')
            ax.text(x[i], def_p90[i] + 140, f"{def_p90[i]} ms", ha='center', fontsize=8, fontweight='bold', color='#C0392B')

    ax.annotate("K3s HPA Prematur (2 Pods)\nPadahal 1 Pod (1.410 ms) << SLO",
                xy=(2, 1190), xytext=(1.55, 420),
                ha='center', fontsize=7.8, fontweight='bold', color='#C0392B',
                bbox=dict(boxstyle='round,pad=0.28', facecolor='#FDEDEC', edgecolor='#C0392B', lw=1.0),
                arrowprops=dict(arrowstyle='->', color='#C0392B', lw=1.1))

    ax.annotate("Trigger Scale-Out (+gnb-2 di Edge)\nP90 > 3.000 ms & Queue Saturated",
                xy=(3, 3180), xytext=(2.35, 3850),
                ha='center', fontsize=7.8, fontweight='bold', color='#935116',
                bbox=dict(boxstyle='round,pad=0.28', facecolor='#FEF9E7', edgecolor='#D35400', lw=1.1),
                arrowprops=dict(arrowstyle='->', color='#D35400', lw=1.2))

    ax.annotate("Steady-State 2 Pods di Edge\nTurun ke 1.890 ms (core-5g Bebas)",
                xy=(4, 1890), xytext=(3.60, 850),
                ha='center', fontsize=7.8, fontweight='bold', color='#117A65',
                bbox=dict(boxstyle='round,pad=0.28', facecolor='#EAFAF1', edgecolor='#117A65', lw=1.1),
                arrowprops=dict(arrowstyle='->', color='#117A65', lw=1.2))

    # Clean in-chart endpoint summary cards at 100 VU
    ax.text(5.08, 3420, "Default K3s: 3.420 ms (> SLO)\n3 Pods Aktif | Terdegradasi Hop Core",
            fontsize=7.6, fontweight='bold', color='#A93226', va='center',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='#FDEDEC', edgecolor='#C0392B', lw=1.0))

    ax.text(5.08, 2620, "Proposed: 2.620 ms (≤ SLO)\nCukup 2 Pods di Edge | core-5g Bebas",
            fontsize=7.6, fontweight='bold', color='#117A65', va='center',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='#EAFAF1', edgecolor='#117A65', lw=1.0))

    ax.set_ylim(0, 4400)
    ax.set_xlim(-0.35, 6.05)
    ax.set_yticks([0, 1000, 2000, 3000, 4000])
    ax.set_yticklabels(["0", "1.000", "2.000", "3.000", "4.000"], fontsize=9, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=8.5, fontweight='bold', color='#222222')

    ax.set_ylabel("P90 Response Time (ms)", fontsize=10, fontweight='bold', color='#222222')
    ax.set_xlabel("Offered Load / Virtual Users (VU) & Laju Request (λ)", fontsize=10, fontweight='bold', color='#222222', labelpad=8)

    add_header(ax,
               "End-to-End Service P90 Response Time vs. Offered Load",
               "Dinamika Latensi vs. Target SLO (3.000 ms): Default K3s (3 Pods) vs. Proposed (Cukup 2 Pods)",
               y_title=1.19, y_sub=1.12)

    leg = ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True,
                    facecolor=CARD_BG, edgecolor='#CCCCCC', fontsize=8.2)
    leg.get_frame().set_boxstyle('round,pad=0.35')

    save_fig(fig, "exp1_slide19_slo_response_time.png")
    plt.close(fig)


# ==============================================================================
# CHART 4 (Slide 20): Exp 2 - Pod Placement Distribution under User Mobility
# ==============================================================================
def make_chart_4():
    fig, ax = plt.subplots(figsize=(8.8, 4.8), facecolor=BG_COLOR)
    style_axes(ax)

    slots = [
        "t₁ (Menit 0–1)\ngnb-2: 80% | gnb-3: 20%",
        "t₂ (Menit 1–2)\ngnb-2: 50% | gnb-3: 50%",
        "t₃ (Menit 2–3)\ngnb-2: 20% | gnb-3: 80%",
        "t₄ (Menit 3–4)\ngnb-2: 10% | gnb-3: 90%",
    ]
    x = np.arange(len(slots))
    width = 0.26
    gap = 0.05

    x_def = x - (width / 2 + gap / 2)
    x_prop = x + (width / 2 + gap / 2)

    def_gnb2 = np.array([1, 1, 1, 1])
    def_gnb3 = np.array([0, 0, 0, 1])

    prop_gnb2 = np.array([1, 1, 0, 0])
    prop_gnb3 = np.array([0, 0, 1, 1])

    ax.bar(x_def, def_gnb2, width, color=C_RED_PROP, alpha=0.85, edgecolor='white', lw=1.1, label='Alokasi Pod pada Node gnb-2 (Edge GPU 2)', zorder=3)
    ax.bar(x_def, def_gnb3, width, bottom=def_gnb2, color=C_GNB3_PROP, alpha=0.85, edgecolor='white', lw=1.1, label='Alokasi Pod pada Node gnb-3 (Edge GPU 1)', zorder=3)

    ax.bar(x_prop, prop_gnb2, width, color=C_RED_PROP, edgecolor='white', lw=1.1, zorder=3)
    ax.bar(x_prop, prop_gnb3, width, bottom=prop_gnb2, color=C_GNB3_PROP, edgecolor='white', lw=1.1, zorder=3)

    scores_prop = [
        "F(gnb-2)=0.57\nF(gnb-3)=0.33",
        "F(gnb-2)=0.48\nF(gnb-3)=0.42",
        "F(gnb-3)=0.51\nF(gnb-2)=0.39",
        "F(gnb-3)=0.69\nF(gnb-2)=0.21",
    ]
    for i in range(len(x)):
        ax.text(x_def[i], 0.5, "gnb-2", ha='center', va='center', color='white', fontweight='bold', fontsize=8.5, zorder=4)
        if def_gnb3[i] > 0:
            ax.text(x_def[i], 1.5, "gnb-3", ha='center', va='center', color='white', fontweight='bold', fontsize=8.5, zorder=4)
            ax.text(x_def[i], 2.03, "2", ha='center', va='bottom', color='#B01E28', fontweight='bold', fontsize=9)
        else:
            ax.text(x_def[i], 1.03, "1", ha='center', va='bottom', color='#555555', fontweight='bold', fontsize=8.5)

        if prop_gnb2[i] > 0:
            ax.text(x_prop[i], 0.5, "gnb-2", ha='center', va='center', color='white', fontweight='bold', fontsize=8.5, zorder=4)
        if prop_gnb3[i] > 0:
            ax.text(x_prop[i], 0.5, "gnb-3", ha='center', va='center', color='white', fontweight='bold', fontsize=8.5, zorder=4)
        ax.text(x_prop[i], 1.03, "1", ha='center', va='bottom', color='#1F618D', fontweight='bold', fontsize=8.5)
        ax.text(x_prop[i], 1.18, scores_prop[i], ha='center', va='bottom', color='#2C3E50', fontsize=7.2, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.18', facecolor='#F8F9F9', edgecolor='#BDC3C7', lw=0.8))

        ax.text(x_def[i], -0.07, "Def", ha='center', va='top', fontsize=8, color='#666666', fontweight='bold')
        ax.text(x_prop[i], -0.07, "Prop", ha='center', va='top', fontsize=8, color='#222222', fontweight='bold')

    ax.annotate("Retained di gnb-2 (Anti Flip-Flop)\nSticky Affinity (+0.15) Cegah Flapping",
                xy=(x_prop[1], 1.48), xytext=(x_prop[1] - 0.35, 1.92),
                ha='center', fontsize=7.8, fontweight='bold', color='#935116',
                bbox=dict(boxstyle='round,pad=0.28', facecolor='#FEF9E7', edgecolor='#D35400', lw=1.1),
                arrowprops=dict(arrowstyle='->', color='#D35400', lw=1.1))

    ax.annotate("Rescheduled: gnb-2 → gnb-3 (1 Pod)\nM_gnb3=0.80 Mengungguli Sticky Affinity",
                xy=(x_prop[2], 1.48), xytext=(x_prop[2] - 0.55, 2.22),
                ha='center', fontsize=7.6, fontweight='bold', color='#1F618D',
                bbox=dict(boxstyle='round,pad=0.28', facecolor='#EBF5FB', edgecolor='#1F618D', lw=1.1),
                arrowprops=dict(arrowstyle='->', color='#1F618D', lw=1.2))

    ax.annotate("K3s HPA Scale-Out: +1 Pod (gnb-3)\nStatis di gnb-2 (Blind Mobilitas UE)",
                xy=(x_def[3], 2.16), xytext=(x_def[3] + 0.05, 2.52),
                ha='center', fontsize=7.6, fontweight='bold', color='#B01E28',
                bbox=dict(boxstyle='round,pad=0.28', facecolor='#FDEDEC', edgecolor='#B01E28', lw=1.1),
                arrowprops=dict(arrowstyle='->', color='#B01E28', lw=1.1))

    ax.set_ylim(0, 2.88)
    ax.set_xlim(-0.5, 3.60)
    ax.set_yticks([0, 1, 2])
    ax.set_xticks(x)
    ax.set_xticklabels(slots, fontsize=8.0, fontweight='bold', color='#222222')
    ax.tick_params(axis='x', pad=18)

    ax.set_ylabel("Active Pods Allocated", fontsize=10, fontweight='bold', color='#222222')
    ax.set_xlabel("Linimasa Pengamatan Mobilitas (Time Slots & Traffic Shift)", fontsize=10, fontweight='bold', color='#222222', labelpad=8)

    add_header(ax,
               "Pod Placement Distribution under User Mobility",
               "Dinamika Alokasi Pod: Default K3s (GPU-HPA Scale-Out 2 Pods) vs. Proposed (Mobility Reschedule 1 Pod)",
               y_title=1.19, y_sub=1.12)

    leg = ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True,
                    facecolor=CARD_BG, edgecolor='#CCCCCC', fontsize=8.2)
    leg.get_frame().set_boxstyle('round,pad=0.35')

    save_fig(fig, "exp2_slide20_mobility_placement.png")
    plt.close(fig)


# ==============================================================================
# CHART 5 (Slide 21): Exp 2 - Per-Node Resource Utilization under User Mobility
# ==============================================================================
def make_chart_5():
    fig, ax = plt.subplots(figsize=(8.8, 4.8), facecolor=BG_COLOR)
    style_axes(ax)

    slots = [
        "t₁ (Menit 0–1)\ngnb-2: 80% | gnb-3: 20%\n[Pod di gnb-2]",
        "t₂ (Menit 1–2)\ngnb-2: 50% | gnb-3: 50%\n[Retain di gnb-2]",
        "t₃ (Menit 2–3)\ngnb-2: 20% | gnb-3: 80%\n[Titik Picu Migrasi]",
        "t₄ (Menit 3–4)\ngnb-2: 10% | gnb-3: 90%\n[Def: 2 Pods | Prop: 1 Pod]",
    ]
    x = np.arange(len(slots))

    prop_gnb2 = [62, 65, 16, 15]
    prop_gnb3 = [10, 14, 58, 60]

    def_gnb2  = [62, 67, 78, 64]
    def_gnb3  = [10, 13, 16, 55]

    ax.axvline(2, color='#888888', linestyle='--', linewidth=1.1, zorder=1)

    ax.plot(x, prop_gnb2, linestyle='-', marker='o', markersize=6.5, lw=2.5, color=C_RED_PROP, label='gnb-2 - Proposed (Solid)', zorder=4)
    ax.plot(x, prop_gnb3, linestyle='-', marker='o', markersize=6.5, lw=2.5, color=C_GNB3_PROP, label='gnb-3 - Proposed (Solid)', zorder=4)
    ax.plot(x, def_gnb2, linestyle='--', marker='o', markersize=5.5, lw=1.9, color=C_RED_DEF, label='gnb-2 - Default K3s (Dashed)', zorder=3)
    ax.plot(x, def_gnb3, linestyle='--', marker='o', markersize=5.5, lw=1.9, color=C_GNB3_DEF, label='gnb-3 - Default K3s (Dashed)', zorder=3)

    ax.annotate("K3s GPU-HPA Scale-Out (+Pod 2)\nUtilisasi gnb-2 Tembus 78%",
                xy=(2, 78), xytext=(2, 91),
                ha='center', fontsize=7.8, fontweight='bold', color='#B01E28',
                bbox=dict(boxstyle='round,pad=0.28', facecolor='#FDEDEC', edgecolor='#B01E28', lw=1.1),
                arrowprops=dict(arrowstyle='->', color='#B01E28', lw=1.1))

    ax.annotate("gnb-3 Aktif (58%)\nLMCache P2P Pull-if-Needed",
                xy=(2, 58), xytext=(2.48, 39),
                ha='center', fontsize=7.8, fontweight='bold', color='#117A65',
                bbox=dict(boxstyle='round,pad=0.28', facecolor='#EAFAF1', edgecolor='#117A65', lw=1.1),
                arrowprops=dict(arrowstyle='->', color='#117A65', lw=1.1))

    ax.annotate("gnb-2 Lepas Beban (Idle 16%)",
                xy=(2, 16), xytext=(2, 4),
                ha='center', fontsize=7.8, fontweight='bold', color='#B01E28',
                bbox=dict(boxstyle='round,pad=0.28', facecolor='#FDEDEC', edgecolor='#B01E28', lw=1.1),
                arrowprops=dict(arrowstyle='->', color='#B01E28', lw=1.1))

    # Compact in-chart endpoint labels
    ax.text(3.06, 65.5, "gnb-2 (Def) - 64%", fontsize=7.8, fontweight='bold', color='#A93226', va='center')
    ax.text(3.06, 60.0, "gnb-3 (Prop) - 60%", fontsize=7.8, fontweight='bold', color=C_GNB3_PROP, va='center')
    ax.text(3.06, 54.0, "gnb-3 (Def) - 55%", fontsize=7.8, fontweight='bold', color='#2874A6', va='center')
    ax.text(3.06, 15.0, "gnb-2 (Prop) - 15%", fontsize=7.8, fontweight='bold', color=C_RED_PROP, va='center')

    ax.set_ylim(0, 103)
    ax.set_xlim(-0.2, 3.65)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=9, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(slots, fontsize=8.5, fontweight='bold', color='#222222')

    ax.set_ylabel("Resource Utilization (%)\n[CPU / RAM / GPU / VRAM]", fontsize=10, fontweight='bold', color='#222222')
    ax.set_xlabel("Linimasa Pengamatan Mobilitas (Time Slots)", fontsize=10, fontweight='bold', color='#222222', labelpad=8)

    add_header(ax,
               "Per-Node Resource Utilization under User Mobility",
               "Dinamika Beban Komputasi gnb-2 vs. gnb-3 pada Beban Konstan 20 VU: Default K3s vs. Proposed",
               y_title=1.22, y_sub=1.15)

    leg = ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True,
                    facecolor=CARD_BG, edgecolor='#CCCCCC', fontsize=8.0)
    leg.get_frame().set_boxstyle('round,pad=0.35')

    save_fig(fig, "exp2_slide21_mobility_resource.png")
    plt.close(fig)


# ==============================================================================
# CHART 6 (Slide 22): Exp 2 - Service P90 Response Time under User Mobility
# ==============================================================================
def make_chart_6():
    fig, ax = plt.subplots(figsize=(8.8, 4.8), facecolor=BG_COLOR)
    style_axes(ax)

    slots = [
        "t₁ (Menit 0–1)\ngnb-2: 80% | gnb-3: 20%\n[Pod di gnb-2]",
        "t₂ (Menit 1–2)\ngnb-2: 50% | gnb-3: 50%\n[Retain di gnb-2]",
        "t₃ (Menit 2–3)\ngnb-2: 20% | gnb-3: 80%\n[Titik Picu Migrasi]",
        "t₄ (Menit 3–4)\ngnb-2: 10% | gnb-3: 90%\n[Def: 2 Pods | Prop: 1 Pod]",
    ]
    x = np.arange(len(slots))

    def_p90  = [1420, 1740, 2420, 1650]
    prop_p90 = [1380, 1520, 1390, 1320]

    ax.axhline(3000, color='#C0392B', linestyle='--', linewidth=1.6, zorder=2)
    ax.text(0.05, 3070, "Target SLO P90 (3.000 ms / 3s)", fontsize=8.5, fontweight='bold', color='#C0392B')

    ax.plot(x, def_p90, linestyle='-', marker='o', markersize=7.0, lw=2.5, color='#C0392B',
            label='Default K3s (GPU-Util HPA Scale-Out 2 Pods)', zorder=3)
    ax.plot(x, prop_p90, linestyle='-', marker='o', markersize=7.0, lw=2.6, color='#1F618D',
            label='Proposed Approach (Mobility Rescheduling ke gnb-3 + Envoy vllm_local)', zorder=4)

    for i in range(len(x) - 1):
        ax.text(x[i], def_p90[i] + 85, f"{def_p90[i]} ms", ha='center', fontsize=8, fontweight='bold', color='#C0392B')
        ax.text(x[i], prop_p90[i] - 135, f"{prop_p90[i]} ms", ha='center', fontsize=8, fontweight='bold', color='#1F618D')

    ax.annotate("Latensi Lintas-Node Naik (2.420 ms)\nMemicu K3s GPU-HPA Scale-Out",
                xy=(2, 2420), xytext=(2, 2730),
                ha='center', fontsize=7.8, fontweight='bold', color='#C0392B',
                bbox=dict(boxstyle='round,pad=0.28', facecolor='#FDEDEC', edgecolor='#C0392B', lw=1.1),
                arrowprops=dict(arrowstyle='->', color='#C0392B', lw=1.1))

    ax.annotate("Reschedule ke gnb-3 (1.390 ms)\nEnvoy vllm_local + LMCache P2P",
                xy=(2, 1390), xytext=(2, 920),
                ha='center', fontsize=7.8, fontweight='bold', color='#1F618D',
                bbox=dict(boxstyle='round,pad=0.28', facecolor='#EBF5FB', edgecolor='#1F618D', lw=1.1),
                arrowprops=dict(arrowstyle='->', color='#1F618D', lw=1.1))

    ax.text(3.06, 1650, "Default K3s:\n1.650 ms (2 Pods)", fontsize=7.8, fontweight='bold', color='#C0392B', va='center')
    ax.text(3.06, 1320, "Proposed:\n1.320 ms (1 Pod)", fontsize=7.8, fontweight='bold', color='#1F618D', va='center')

    ax.set_ylim(750, 3320)
    ax.set_xlim(-0.2, 3.65)
    ax.set_yticks([1000, 1500, 2000, 2500, 3000])
    ax.set_yticklabels(["1.000", "1.500", "2.000", "2.500", "3.000"], fontsize=9, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(slots, fontsize=8.5, fontweight='bold', color='#222222')

    ax.set_ylabel("P90 Response Time (ms)", fontsize=10, fontweight='bold', color='#222222')
    ax.set_xlabel("Linimasa Pengamatan Mobilitas (Time Slots & Traffic Shift)", fontsize=10, fontweight='bold', color='#222222', labelpad=8)

    add_header(ax,
               "Service P90 Response Time under User Mobility",
               "Dinamika Latensi Layanan terhadap Ambang SLO (3.000 ms) pada Beban Konstan 20 VU",
               y_title=1.22, y_sub=1.15)

    leg = ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=1, frameon=True,
                    facecolor=CARD_BG, edgecolor='#CCCCCC', fontsize=8.0)
    leg.get_frame().set_boxstyle('round,pad=0.35')

    save_fig(fig, "exp2_slide22_mobility_slo.png")
    plt.close(fig)


if __name__ == "__main__":
    make_chart_1()
    make_chart_2()
    make_chart_3()
    make_chart_4()
    make_chart_5()
    make_chart_6()
