#!/usr/bin/env python3
"""
Standalone Cross-Suite Matrix Visualizer and LaTeX/JSON Synthesis Generator
for the 5G MEC Placement Controller 2x3 Benchmark Suite:
  - Suites: envoy_spillover, envoy_roundrobin, envoy_local
  - Policies: run_baseline (gpu_hpa) vs. run_proposed (adaptive)

Generates:
  1. 24_cross_suite_master_dashboard.png (16x11 in, 300 dpi, 2x2 panel)
  2. 25_spatial_routing_comparison.png (16x11 in, 300 dpi, 2x2 panel across tiers 7, 14, 21, 28)
  3. thesis_2x3_evaluation_summary.json
  4. thesis_2x3_evaluation_tables.tex
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.text as mtext
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
logger = logging.getLogger("plot-thesis-cross-suite")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.2,
    "figure.titlesize": 13.5,
})

SUITES: list[tuple[str, str, str]] = [
    ("envoy_spillover", "Spillover", "Locality + Spillover"),
    ("envoy_roundrobin", "Round-Robin", "Uniform Cluster RR"),
    ("envoy_local", "Strict Locality", "Siloed Cell Edge"),
]

POLICIES: list[tuple[str, str, str]] = [
    ("run_baseline", "baseline", "Baseline (gpu_hpa)"),
    ("run_proposed", "proposed", "Proposed (adaptive)"),
]

TIERS: list[int] = [7, 14, 21, 28]
GPU_NODES: list[str] = ["core-5g", "gnb-2", "gnb-3"]
RTT_SLO_MS: float = 3000.0
TTFT_SLO_MS: float = 1000.0


def check_text_overlaps(fig: plt.Figure, ax: plt.Axes, padding: float = 1.0) -> list[tuple[str, str]]:
    """Verify bounding-box overlaps among text annotations on an axis."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bboxes = []
    labels = []
    for artist in ax.get_children():
        if isinstance(artist, plt.Text) and artist.get_visible() and artist.get_text().strip():
            bbox = mtext.Text.get_window_extent(artist, renderer=renderer)
            if bbox.width > 2 and bbox.height > 2:
                bboxes.append(bbox.padded(padding))
                labels.append(artist.get_text().replace("\n", " "))
    overlaps = []
    for i in range(len(bboxes)):
        for j in range(i + 1, len(bboxes)):
            if bboxes[i].overlaps(bboxes[j]):
                overlaps.append((labels[i], labels[j]))
    return overlaps


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _compute_jains_index(values: list[int | float]) -> float:
    if not values:
        return 0.0
    arr = np.asarray(values, dtype=float)
    denom = float(len(arr) * np.sum(arr ** 2))
    if denom <= 0.0:
        return 0.0
    return float((np.sum(arr) ** 2) / denom)


def _load_requests_csv(run_dir: Path) -> list[dict[str, Any]]:
    csv_files = sorted(run_dir.glob("requests_*_*.csv"))
    if not csv_files:
        csv_files = sorted(run_dir.glob("requests_*.csv"))
    if not csv_files:
        return []

    records: list[dict[str, Any]] = []
    for csv_path in csv_files:
        try:
            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if str(row.get("is_warmup", "")).strip().lower() in ("true", "1"):
                        continue
                    records.append(row)
        except Exception as exc:
            logger.warning("Failed reading request CSV %s: %s", csv_path, exc)
        if records:
            break
    return records


def _load_summary_json(run_dir: Path) -> dict[str, Any]:
    json_path = run_dir / "unified_benchmark_summary.json"
    if not json_path.exists():
        return {}
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        logger.warning("Failed reading summary JSON %s: %s", json_path, exc)
        return {}


def _load_telemetry_jsonl(run_dir: Path) -> list[dict[str, Any]]:
    jsonl_files = sorted(run_dir.glob("telemetry_*.jsonl"))
    if not jsonl_files:
        return []
    snapshots: list[dict[str, Any]] = []
    try:
        with open(jsonl_files[0], "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    snapshots.append(json.loads(line))
                except Exception:
                    continue
    except Exception as exc:
        logger.warning("Failed reading telemetry JSONL %s: %s", jsonl_files[0], exc)
    snapshots.sort(key=lambda s: _safe_float(s.get("timestamp"), 0.0))
    return snapshots


def _compute_backhaul_mb(summary: dict[str, Any], records: list[dict[str, Any]]) -> float:
    phases = summary.get("phases", []) if isinstance(summary, dict) else []
    total_mb = 0.0
    for p in phases:
        if not isinstance(p, dict):
            continue
        if "backhaul_tx_mb" in p or "backhaul_rx_mb" in p:
            total_mb += _safe_float(p.get("backhaul_tx_mb")) + _safe_float(p.get("backhaul_rx_mb"))
        elif "network_tx_mb" in p or "network_rx_mb" in p:
            total_mb += _safe_float(p.get("network_tx_mb")) + _safe_float(p.get("network_rx_mb"))
        elif "total_backhaul_transfer_mb" in p:
            total_mb += _safe_float(p.get("total_backhaul_transfer_mb"))
        elif any(k in p for k in ("gnb2_net_tx_mb", "gnb2_net_rx_mb", "gnb3_net_tx_mb", "gnb3_net_rx_mb")):
            total_mb += (
                _safe_float(p.get("gnb2_net_tx_mb"))
                + _safe_float(p.get("gnb2_net_rx_mb"))
                + _safe_float(p.get("gnb3_net_tx_mb"))
                + _safe_float(p.get("gnb3_net_rx_mb"))
            )

    if total_mb <= 0.0 and records:
        cross_site_reqs = 0
        for r in records:
            target_gnb = str(r.get("target_gnb", "")).strip()
            upf_site = str(r.get("upf_site", "")).strip()
            net_trans = _safe_float(r.get("network_transport_ms"), 0.0)
            if (target_gnb and upf_site and target_gnb != upf_site) or net_trans > 25.0:
                cross_site_reqs += 1
        total_mb = float(cross_site_reqs)
    return float(total_mb)


def _compute_telemetry_integrals(
    snapshots: list[dict[str, Any]],
    t_window: tuple[float, float] | None = None,
) -> dict[str, Any]:
    if not snapshots:
        return {
            "sample_count": 0,
            "duration_s": 0.0,
            "mean_active_pods": 0.0,
            "active_pod_seconds": 0.0,
            "gpu_util_seconds": 0.0,
            "active_node_seconds": 0.0,
            "mean_gpu_util_pct": 0.0,
            "mean_active_nodes": 0.0,
        }

    filtered = snapshots
    if t_window is not None:
        t_start, t_end = t_window
        in_win = [
            s for s in snapshots
            if (t_start - 5.0) <= _safe_float(s.get("timestamp"), 0.0) <= (t_end + 5.0)
        ]
        if in_win:
            filtered = in_win

    timestamps = np.array([_safe_float(s.get("timestamp"), 0.0) for s in filtered], dtype=float)
    raw_dt = np.diff(timestamps, prepend=timestamps[0])
    median_dt = float(np.median(raw_dt[1:])) if len(raw_dt) > 1 else 5.0
    if median_dt <= 0.0 or median_dt > 15.0:
        median_dt = 5.0
    raw_dt[0] = median_dt
    dt = np.clip(raw_dt, 0.0, 15.0)

    ready_replicas = np.array([_safe_float(s.get("ready_replicas"), 0.0) for s in filtered], dtype=float)

    gpu_util_sum_frac = np.zeros(len(filtered), dtype=float)
    active_nodes_count = np.zeros(len(filtered), dtype=float)

    for idx, snap in enumerate(filtered):
        nodes_dict = snap.get("nodes", {}) or {}
        pods_per_node = snap.get("pods_per_node", {}) or {}
        gpu_frac = 0.0
        n_active = 0
        for node_name in GPU_NODES:
            nd = nodes_dict.get(node_name, {}) or {}
            gpu_frac += _safe_float(nd.get("gpu_util_pct"), 0.0) / 100.0
            active_pods_n = _safe_int(nd.get("active_pods"), _safe_int(pods_per_node.get(node_name), 0))
            if active_pods_n > 0:
                n_active += 1
        gpu_util_sum_frac[idx] = gpu_frac
        active_nodes_count[idx] = float(n_active)

    total_dt = float(np.sum(dt))
    active_pod_seconds = float(np.sum(ready_replicas * dt))
    gpu_util_seconds = float(np.sum(gpu_util_sum_frac * dt))
    active_node_seconds = float(np.sum(active_nodes_count * dt))

    return {
        "sample_count": int(len(filtered)),
        "duration_s": total_dt,
        "mean_active_pods": float(np.mean(ready_replicas)) if len(ready_replicas) > 0 else 0.0,
        "active_pod_seconds": active_pod_seconds,
        "gpu_util_seconds": gpu_util_seconds,
        "active_node_seconds": active_node_seconds,
        "mean_gpu_util_pct": float(np.mean(gpu_util_sum_frac * 100.0 / max(1, len(GPU_NODES)))),
        "mean_active_nodes": float(np.mean(active_nodes_count)) if len(active_nodes_count) > 0 else 0.0,
    }


def evaluate_run(
    suite_key: str,
    policy_dir_name: str,
    policy_key: str,
    run_dir: Path,
    slo_penalty_ms: float = 30000.0,
) -> dict[str, Any]:
    """Compute all required suite/policy metrics from CSV, summary JSON, and telemetry JSONL."""
    records = _load_requests_csv(run_dir)
    summary = _load_summary_json(run_dir)
    snapshots = _load_telemetry_jsonl(run_dir)

    offered_reqs = len(records)
    admitted_200 = 0
    shed_503 = 0
    timeout_0 = 0
    other_failed_reqs = 0
    all_req_rtt_slo_pass_reqs = 0
    all_req_ttft_slo_pass_reqs = 0
    strict_goodput_reqs = 0

    admitted_ttft_list: list[float] = []
    admitted_rtt_list: list[float] = []
    effective_offered_rtt_list: list[float] = []
    effective_offered_ttft_list: list[float] = []

    req_timestamps: list[float] = []
    ue_goodput_overall: dict[str, int] = defaultdict(int)

    tier_records: dict[int, list[dict[str, Any]]] = {wl: [] for wl in TIERS}

    for r in records:
        status = _safe_int(r.get("http_status"), -1)
        ttft = _safe_float(r.get("ttft_ms"), 0.0)
        rtt = _safe_float(r.get("rtt_ms"), 0.0)
        wl = _safe_int(r.get("workload_ue"), 0)
        ue_ip = str(r.get("ue_ip", "unknown")).strip()
        t_start = _safe_float(r.get("start_time"), 0.0)
        t_end = _safe_float(r.get("end_time"), t_start)

        if t_start > 0.0:
            req_timestamps.append(t_start)
        if t_end > 0.0:
            req_timestamps.append(t_end)

        if wl in tier_records:
            tier_records[wl].append(r)

        ue_goodput_overall.setdefault(ue_ip, 0)

        if status == 200:
            admitted_200 += 1
            admitted_ttft_list.append(ttft)
            admitted_rtt_list.append(rtt)
            effective_offered_rtt_list.append(rtt)
            effective_offered_ttft_list.append(ttft)

            rtt_ok = rtt <= RTT_SLO_MS
            ttft_ok = ttft <= TTFT_SLO_MS
            if rtt_ok:
                all_req_rtt_slo_pass_reqs += 1
            if ttft_ok:
                all_req_ttft_slo_pass_reqs += 1
            if rtt_ok and ttft_ok:
                strict_goodput_reqs += 1
                ue_goodput_overall[ue_ip] += 1
        elif status == 503:
            shed_503 += 1
            effective_offered_rtt_list.append(slo_penalty_ms)
            effective_offered_ttft_list.append(slo_penalty_ms)
        elif status == 0:
            timeout_0 += 1
            effective_offered_rtt_list.append(slo_penalty_ms)
            effective_offered_ttft_list.append(slo_penalty_ms)
        else:
            other_failed_reqs += 1
            effective_offered_rtt_list.append(slo_penalty_ms)
            effective_offered_ttft_list.append(slo_penalty_ms)

    # Fallback to summary JSON if CSV was missing/empty
    if offered_reqs == 0 and summary.get("phases"):
        phases = summary["phases"]
        offered_reqs = sum(_safe_int(p.get("total_requests")) for p in phases)
        admitted_200 = sum(_safe_int(p.get("success_requests")) for p in phases)
        shed_503 = sum(_safe_int(p.get("failed_503_requests")) for p in phases)
        timeout_0 = sum(_safe_int(p.get("failed_timeout_requests")) for p in phases)
        strict_goodput_reqs = sum(_safe_int(p.get("goodput_slo_requests")) for p in phases)
        all_req_rtt_slo_pass_reqs = sum(
            max(0, _safe_int(p.get("success_requests")) - _safe_int(p.get("slo_violations")))
            for p in phases
        )
        all_req_ttft_slo_pass_reqs = sum(
            max(0, _safe_int(p.get("success_requests")) - _safe_int(p.get("ttft_slo_violations")))
            for p in phases
        )

    admission_pct = (admitted_200 / offered_reqs * 100.0) if offered_reqs > 0 else 0.0
    shed_503_pct = (shed_503 / offered_reqs * 100.0) if offered_reqs > 0 else 0.0
    timeout_0_pct = (timeout_0 / offered_reqs * 100.0) if offered_reqs > 0 else 0.0
    all_req_rtt_slo_pass_pct = (all_req_rtt_slo_pass_reqs / offered_reqs * 100.0) if offered_reqs > 0 else 0.0
    all_req_ttft_slo_pass_pct = (all_req_ttft_slo_pass_reqs / offered_reqs * 100.0) if offered_reqs > 0 else 0.0
    strict_goodput_pct = (strict_goodput_reqs / offered_reqs * 100.0) if offered_reqs > 0 else 0.0

    if admitted_200 > 0 and admitted_ttft_list:
        admitted_ttft_p50_ms = float(np.percentile(admitted_ttft_list, 50))
        admitted_ttft_p90_ms = float(np.percentile(admitted_ttft_list, 90))
        admitted_rtt_p50_ms = float(np.percentile(admitted_rtt_list, 50))
        admitted_rtt_p90_ms = float(np.percentile(admitted_rtt_list, 90))
    else:
        admitted_ttft_p50_ms = 0.0
        admitted_ttft_p90_ms = 0.0
        admitted_rtt_p50_ms = 0.0
        admitted_rtt_p90_ms = 0.0

    if offered_reqs > 0 and effective_offered_rtt_list:
        effective_offered_rtt_p50_ms = float(np.percentile(effective_offered_rtt_list, 50))
        effective_offered_rtt_p90_ms = float(np.percentile(effective_offered_rtt_list, 90))
        effective_offered_ttft_p90_ms = float(np.percentile(effective_offered_ttft_list, 90))
    else:
        effective_offered_rtt_p50_ms = 0.0
        effective_offered_rtt_p90_ms = 0.0
        effective_offered_ttft_p90_ms = 0.0

    # Telemetry integrals
    t_window = (min(req_timestamps), max(req_timestamps)) if req_timestamps else None
    telem_stats = _compute_telemetry_integrals(snapshots, t_window=None)
    telem_active_window_stats = _compute_telemetry_integrals(snapshots, t_window=t_window)

    # Per-tier metrics for Figure 25
    tiers_summary: dict[str, dict[str, Any]] = {}
    jains_by_tier_vals: list[float] = []

    for wl in TIERS:
        t_recs = tier_records.get(wl, [])
        t_offered = len(t_recs)
        t_adm = 0
        t_503 = 0
        t_0 = 0
        t_rtt_pass = 0
        t_ttft_pass = 0
        t_gp = 0
        t_ue_gp: dict[str, int] = defaultdict(int)
        t_ue_adm: dict[str, int] = defaultdict(int)
        t_times: list[float] = []

        for r in t_recs:
            st = _safe_int(r.get("http_status"), -1)
            ttft = _safe_float(r.get("ttft_ms"), 0.0)
            rtt = _safe_float(r.get("rtt_ms"), 0.0)
            ip = str(r.get("ue_ip", "unknown")).strip()
            ts = _safe_float(r.get("start_time"), 0.0)
            te = _safe_float(r.get("end_time"), ts)
            if ts > 0.0:
                t_times.append(ts)
            if te > 0.0:
                t_times.append(te)

            t_ue_gp.setdefault(ip, 0)
            t_ue_adm.setdefault(ip, 0)

            if st == 200:
                t_adm += 1
                t_ue_adm[ip] += 1
                if rtt <= RTT_SLO_MS:
                    t_rtt_pass += 1
                if ttft <= TTFT_SLO_MS:
                    t_ttft_pass += 1
                if rtt <= RTT_SLO_MS and ttft <= TTFT_SLO_MS:
                    t_gp += 1
                    t_ue_gp[ip] += 1
            elif st == 503:
                t_503 += 1
            elif st == 0:
                t_0 += 1

        j_gp = _compute_jains_index(list(t_ue_gp.values())) if t_ue_gp else 0.0
        j_adm = _compute_jains_index(list(t_ue_adm.values())) if t_ue_adm else 0.0
        jains_by_tier_vals.append(j_gp)

        # Tier mean active pods from telemetry
        tier_mean_pods = 0.0
        if snapshots and t_times:
            t_min, t_max = min(t_times), max(t_times)
            in_tier = [
                s for s in snapshots
                if t_min <= _safe_float(s.get("timestamp"), 0.0) <= t_max
            ]
            if not in_tier:
                mid = 0.5 * (t_min + t_max)
                nearest = min(snapshots, key=lambda s: abs(_safe_float(s.get("timestamp"), 0.0) - mid))
                in_tier = [nearest]
            tier_mean_pods = float(np.mean([_safe_float(s.get("ready_replicas"), 0.0) for s in in_tier]))

        t_rtt_pass_pct = (t_rtt_pass / t_offered * 100.0) if t_offered > 0 else 0.0
        t_gp_pct = (t_gp / t_offered * 100.0) if t_offered > 0 else 0.0
        t_slo_viol_pct = 100.0 - t_rtt_pass_pct if t_offered > 0 else 100.0
        t_joint_viol_pct = 100.0 - t_gp_pct if t_offered > 0 else 100.0

        tiers_summary[str(wl)] = {
            "workload_ue": wl,
            "offered_reqs": t_offered,
            "admitted_200": t_adm,
            "shed_503": t_503,
            "timeout_0": t_0,
            "all_req_rtt_slo_pass_reqs": t_rtt_pass,
            "all_req_rtt_slo_pass_pct": t_rtt_pass_pct,
            "all_req_rtt_slo_violation_pct": t_slo_viol_pct,
            "all_req_ttft_slo_pass_reqs": t_ttft_pass,
            "strict_goodput_reqs": t_gp,
            "strict_goodput_pct": t_gp_pct,
            "joint_slo_violation_pct": t_joint_viol_pct,
            "jains_fairness_index": j_gp,
            "jains_admitted_fairness_index": j_adm,
            "mean_active_pods": tier_mean_pods,
        }

    overall_jains = _compute_jains_index(list(ue_goodput_overall.values())) if ue_goodput_overall else 0.0
    mean_tier_jains = float(np.mean(jains_by_tier_vals)) if jains_by_tier_vals else 0.0
    backhaul_traffic_mb = _compute_backhaul_mb(summary, records)

    return {
        "suite": suite_key,
        "policy": policy_key,
        "run_dir": str(run_dir),
        "offered_reqs": offered_reqs,
        "admitted_200": admitted_200,
        "shed_503": shed_503,
        "timeout_0": timeout_0,
        "admission_pct": admission_pct,
        "shed_503_pct": shed_503_pct,
        "timeout_0_pct": timeout_0_pct,
        "all_req_rtt_slo_pass_reqs": all_req_rtt_slo_pass_reqs,
        "all_req_rtt_slo_pass_pct": all_req_rtt_slo_pass_pct,
        "all_req_rtt_slo_violation_pct": 100.0 - all_req_rtt_slo_pass_pct if offered_reqs > 0 else 100.0,
        "all_req_ttft_slo_pass_reqs": all_req_ttft_slo_pass_reqs,
        "all_req_ttft_slo_pass_pct": all_req_ttft_slo_pass_pct,
        "strict_goodput_reqs": strict_goodput_reqs,
        "strict_goodput_pct": strict_goodput_pct,
        "joint_slo_violation_pct": 100.0 - strict_goodput_pct if offered_reqs > 0 else 100.0,
        "admitted_ttft_p50_ms": admitted_ttft_p50_ms,
        "admitted_ttft_p90_ms": admitted_ttft_p90_ms,
        "admitted_rtt_p50_ms": admitted_rtt_p50_ms,
        "admitted_rtt_p90_ms": admitted_rtt_p90_ms,
        "effective_offered_rtt_p50_ms": effective_offered_rtt_p50_ms,
        "effective_offered_rtt_p90_ms": effective_offered_rtt_p90_ms,
        "effective_offered_ttft_p90_ms": effective_offered_ttft_p90_ms,
        "slo_penalty_ms": slo_penalty_ms,
        "jains_fairness_index": overall_jains,
        "jains_fairness_mean_tiers": mean_tier_jains,
        "backhaul_traffic_mb": backhaul_traffic_mb,
        "mean_active_pods": telem_stats["mean_active_pods"],
        "active_pod_seconds": telem_stats["active_pod_seconds"],
        "gpu_util_seconds": telem_stats["gpu_util_seconds"],
        "active_node_seconds": telem_stats["active_node_seconds"],
        "telemetry_duration_s": telem_stats["duration_s"],
        "telemetry_sample_count": telem_stats["sample_count"],
        "active_window_telemetry": telem_active_window_stats,
        "tiers": tiers_summary,
    }


def plot_figure_24_master_dashboard(
    matrix: dict[str, dict[str, dict[str, Any]]],
    out_path: Path,
    slo_penalty_ms: float,
) -> None:
    """Generate Figure 24: 2x2 Cross-Suite Master Dashboard (16x11 in, 300 dpi)."""
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.0), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    plt.subplots_adjust(hspace=0.34, wspace=0.24, top=0.90, bottom=0.08, left=0.07, right=0.97)

    fig.suptitle(
        "5G MEC 2×3 Evaluation Matrix: Routing Mechanisms × Placement Policies (16 Mobility Phases, Tiers 7–28 UEs)",
        fontsize=13.5,
        fontweight="bold",
        y=0.965,
    )

    x = np.arange(len(SUITES))
    suite_labels = [f"{short}\n({desc})" for _, short, desc in SUITES]

    # -------------------------------------------------------------------------
    # Panel A: All-Request RTT-SLO Pass (%) and Joint Strict Goodput (%)
    # -------------------------------------------------------------------------
    ax_a = axes[0, 0]
    w_a = 0.19

    b_rtt_pass = [matrix[s][p]["all_req_rtt_slo_pass_pct"] for s, _, _ in SUITES for p in ("baseline",)]
    p_rtt_pass = [matrix[s][p]["all_req_rtt_slo_pass_pct"] for s, _, _ in SUITES for p in ("proposed",)]
    b_goodput = [matrix[s][p]["strict_goodput_pct"] for s, _, _ in SUITES for p in ("baseline",)]
    p_goodput = [matrix[s][p]["strict_goodput_pct"] for s, _, _ in SUITES for p in ("proposed",)]

    bars_a1 = ax_a.bar(
        x - 1.5 * w_a, b_rtt_pass, w_a,
        label="Baseline All-Req RTT-SLO Pass (≤3s)",
        color="#f5b7b1", edgecolor="#922b21", linewidth=0.8, hatch="//",
    )
    bars_a2 = ax_a.bar(
        x - 0.5 * w_a, p_rtt_pass, w_a,
        label="Proposed All-Req RTT-SLO Pass (≤3s)",
        color="#aed6f1", edgecolor="#1b4f72", linewidth=0.8, hatch="//",
    )
    bars_a3 = ax_a.bar(
        x + 0.5 * w_a, b_goodput, w_a,
        label="Baseline Joint Strict Goodput (TTFT≤1s & RTT≤3s)",
        color="#c0392b", edgecolor="#641e16", linewidth=0.8,
    )
    bars_a4 = ax_a.bar(
        x + 1.5 * w_a, p_goodput, w_a,
        label="Proposed Joint Strict Goodput (TTFT≤1s & RTT≤3s)",
        color="#1f618d", edgecolor="#154360", linewidth=0.8,
    )

    for bars, col in [
        (bars_a1, "#7b241c"),
        (bars_a2, "#1b4f72"),
        (bars_a3, "#922b21"),
        (bars_a4, "#154360"),
    ]:
        for bar in bars:
            h = bar.get_height()
            ax_a.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.4,
                f"{h:.1f}%",
                ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color=col,
            )

    ax_a.set_title("(a) All-Request RTT-SLO Compliance & Joint Strict Goodput (%)", fontweight="bold", pad=10)
    ax_a.set_ylabel("Compliance Across All Offered Requests (%)")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(suite_labels)
    ax_a.set_ylim(0, 118)
    ax_a.grid(axis="y", linestyle="--", alpha=0.4)
    ax_a.legend(loc="upper left", ncol=1, framealpha=0.92, fontsize=7.6)

    # -------------------------------------------------------------------------
    # Panel B: Admitted TTFT P90 (ms) Across Suites with Outage Marker & SLO Line
    # -------------------------------------------------------------------------
    ax_b = axes[0, 1]
    w_b = 0.30

    b_ttft_p90 = [matrix[s]["baseline"]["admitted_ttft_p90_ms"] for s, _, _ in SUITES]
    p_ttft_p90 = [matrix[s]["proposed"]["admitted_ttft_p90_ms"] for s, _, _ in SUITES]
    b_adm_cnt = [matrix[s]["baseline"]["admitted_200"] for s, _, _ in SUITES]
    p_adm_cnt = [matrix[s]["proposed"]["admitted_200"] for s, _, _ in SUITES]

    bars_b1 = ax_b.bar(
        x - w_b / 2.0, b_ttft_p90, w_b,
        label="Baseline Admitted TTFT P90 (gpu_hpa)",
        color="#c0392b", edgecolor="#641e16", linewidth=0.9,
    )
    bars_b2 = ax_b.bar(
        x + w_b / 2.0, p_ttft_p90, w_b,
        label="Proposed Admitted TTFT P90 (adaptive)",
        color="#2980b9", edgecolor="#154360", linewidth=0.9,
    )

    ax_b.axhline(
        TTFT_SLO_MS, color="#d35400", linestyle="--", linewidth=1.6,
        label=f"TTFT SLO Target ({TTFT_SLO_MS:,.0f} ms)",
    )

    max_ttft = max(max(b_ttft_p90 + p_ttft_p90, default=1500.0), 1500.0)
    ax_b.set_ylim(0, max_ttft * 1.28)

    for idx, (bar, adm) in enumerate(zip(bars_b1, b_adm_cnt)):
        bx = bar.get_x() + bar.get_width() / 2.0
        bh = bar.get_height()
        if adm == 0:
            marker_y = max_ttft * 0.14
            ax_b.plot(
                [bx], [marker_y], marker="X", markersize=11,
                color="#c0392b", markeredgecolor="#641e16", zorder=6,
                label="× 100% Outage (0 Admitted)" if idx == 2 else "_nolegend_",
            )
            ax_b.annotate(
                f"× 100% Outage\n(0 / {matrix[SUITES[idx][0]]['baseline']['offered_reqs']:,} Admitted;\n"
                f"Penalty P90={slo_penalty_ms:,.0f} ms)",
                xy=(bx, marker_y + max_ttft * 0.04),
                xytext=(bx - 0.12, max_ttft * 0.50),
                ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color="#922b21",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#fdedec", edgecolor="#c0392b", lw=0.9),
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.1),
            )
        else:
            ax_b.text(
                bx, bh + max_ttft * 0.025,
                f"{bh:,.1f} ms",
                ha="center", va="bottom",
                fontsize=8.2, fontweight="bold", color="#922b21",
            )

    for idx, (bar, adm) in enumerate(zip(bars_b2, p_adm_cnt)):
        bx = bar.get_x() + bar.get_width() / 2.0
        bh = bar.get_height()
        if adm == 0:
            marker_y = max_ttft * 0.14
            ax_b.plot([bx], [marker_y], marker="X", markersize=11, color="#1f618d", zorder=6)
        else:
            ax_b.text(
                bx, bh + max_ttft * 0.025,
                f"{bh:,.1f} ms",
                ha="center", va="bottom",
                fontsize=8.2, fontweight="bold", color="#154360",
            )

    ax_b.set_title("(b) Admitted Request TTFT P90 Latency (ms) & Outage Sensitivity", fontweight="bold", pad=10)
    ax_b.set_ylabel("Admitted TTFT P90 Latency (ms)")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(suite_labels)
    ax_b.grid(axis="y", linestyle="--", alpha=0.4)
    ax_b.legend(loc="upper left", framealpha=0.92, fontsize=7.8)

    # -------------------------------------------------------------------------
    # Panel C: Request Disposition Breakdown (%) Across Suites (Stacked Bars)
    # -------------------------------------------------------------------------
    ax_c = axes[1, 0]
    w_c = 0.28

    for p_idx, (p_key, p_short, offset) in enumerate([
        ("baseline", "B: gpu_hpa", -w_c * 0.58),
        ("proposed", "P: adaptive", +w_c * 0.58),
    ]):
        adm_pcts = np.array([matrix[s][p_key]["admission_pct"] for s, _, _ in SUITES], dtype=float)
        shed_pcts = np.array([matrix[s][p_key]["shed_503_pct"] for s, _, _ in SUITES], dtype=float)
        to_pcts = np.array([matrix[s][p_key]["timeout_0_pct"] for s, _, _ in SUITES], dtype=float)
        pos = x + offset

        ax_c.bar(
            pos, adm_pcts, w_c,
            color="#27ae60" if p_key == "proposed" else "#52be80",
            edgecolor="#1e8449", linewidth=0.8,
            label="Admitted 200 OK (%)" if p_idx == 1 else "_nolegend_",
        )
        ax_c.bar(
            pos, shed_pcts, w_c, bottom=adm_pcts,
            color="#e67e22", edgecolor="#a04000", linewidth=0.8,
            label="Circuit-Shed 503 (%)" if p_idx == 1 else "_nolegend_",
        )
        ax_c.bar(
            pos, to_pcts, w_c, bottom=adm_pcts + shed_pcts,
            color="#5d6d7e", edgecolor="#2c3e50", linewidth=0.8,
            label="Timeout Status 0 (%)" if p_idx == 1 else "_nolegend_",
        )

        for s_idx, (s_key, _, _) in enumerate(SUITES):
            m = matrix[s_key][p_key]
            # Policy tag at top of bar
            tag = "Base" if p_key == "baseline" else "Prop"
            ax_c.text(
                pos[s_idx], 102.0,
                f"{tag}\n(N={m['offered_reqs']:,})",
                ha="center", va="bottom",
                fontsize=7.2, fontweight="bold", color="#2c3e50",
            )
            if adm_pcts[s_idx] >= 12.0:
                ax_c.text(
                    pos[s_idx], adm_pcts[s_idx] * 0.5,
                    f"200:\n{adm_pcts[s_idx]:.1f}%",
                    ha="center", va="center",
                    fontsize=7.3, fontweight="bold", color="#ffffff",
                )
            if shed_pcts[s_idx] >= 12.0:
                ax_c.text(
                    pos[s_idx], adm_pcts[s_idx] + shed_pcts[s_idx] * 0.5,
                    f"503:\n{shed_pcts[s_idx]:.1f}%",
                    ha="center", va="center",
                    fontsize=7.3, fontweight="bold", color="#ffffff",
                )

    ax_c.set_title("(c) Request Disposition Breakdown (Admitted 200 vs. Shed 503 vs. Timeout 0)", fontweight="bold", pad=10)
    ax_c.set_ylabel("Share of Offered Requests (%)")
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(suite_labels)
    ax_c.set_ylim(0, 119)
    ax_c.grid(axis="y", linestyle="--", alpha=0.4)
    ax_c.legend(loc="lower right", framealpha=0.94, fontsize=8.0)

    # -------------------------------------------------------------------------
    # Panel D: Compute Resource Integrals (Active-Pod-Seconds & GPU-Util-Seconds)
    # -------------------------------------------------------------------------
    ax_d = axes[1, 1]
    w_d = 0.19

    b_pod_sec = [matrix[s]["baseline"]["active_pod_seconds"] for s, _, _ in SUITES]
    p_pod_sec = [matrix[s]["proposed"]["active_pod_seconds"] for s, _, _ in SUITES]
    b_gpu_sec = [matrix[s]["baseline"]["gpu_util_seconds"] for s, _, _ in SUITES]
    p_gpu_sec = [matrix[s]["proposed"]["gpu_util_seconds"] for s, _, _ in SUITES]
    b_mean_pods = [matrix[s]["baseline"]["mean_active_pods"] for s, _, _ in SUITES]
    p_mean_pods = [matrix[s]["proposed"]["mean_active_pods"] for s, _, _ in SUITES]

    bars_d1 = ax_d.bar(
        x - 1.5 * w_d, b_pod_sec, w_d,
        label="Baseline Active-Pod-Seconds (pod·s)",
        color="#c0392b", edgecolor="#641e16", linewidth=0.8,
    )
    bars_d2 = ax_d.bar(
        x - 0.5 * w_d, p_pod_sec, w_d,
        label="Proposed Active-Pod-Seconds (pod·s)",
        color="#2980b9", edgecolor="#154360", linewidth=0.8,
    )
    bars_d3 = ax_d.bar(
        x + 0.5 * w_d, b_gpu_sec, w_d,
        label="Baseline GPU-Util-Seconds (GPU·s)",
        color="#f5b7b1", edgecolor="#922b21", linewidth=0.8, hatch="\\\\",
    )
    bars_d4 = ax_d.bar(
        x + 1.5 * w_d, p_gpu_sec, w_d,
        label="Proposed GPU-Util-Seconds (GPU·s)",
        color="#aed6f1", edgecolor="#1b4f72", linewidth=0.8, hatch="\\\\",
    )

    max_sec = max(b_pod_sec + p_pod_sec + b_gpu_sec + p_gpu_sec + [1000.0])
    ax_d.set_ylim(0, max_sec * 1.28)

    for idx, bar in enumerate(bars_d1):
        h = bar.get_height()
        ax_d.text(
            bar.get_x() + bar.get_width() / 2.0, h + max_sec * 0.02,
            f"{h:,.0f}\n(μ={b_mean_pods[idx]:.2f}p)",
            ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#7b241c",
        )
    for idx, bar in enumerate(bars_d2):
        h = bar.get_height()
        ax_d.text(
            bar.get_x() + bar.get_width() / 2.0, h + max_sec * 0.02,
            f"{h:,.0f}\n(μ={p_mean_pods[idx]:.2f}p)",
            ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#154360",
        )
    for bar in bars_d3:
        h = bar.get_height()
        ax_d.text(
            bar.get_x() + bar.get_width() / 2.0, h + max_sec * 0.02,
            f"{h:,.0f}s",
            ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#922b21",
        )
    for bar in bars_d4:
        h = bar.get_height()
        ax_d.text(
            bar.get_x() + bar.get_width() / 2.0, h + max_sec * 0.02,
            f"{h:,.0f}s",
            ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1b4f72",
        )

    ax_d.set_title("(d) Telemetry Compute Integrals: Active-Pod-Seconds & GPU-Util-Seconds", fontweight="bold", pad=10)
    ax_d.set_ylabel("Time-Integrated Resource Usage (pod·s / GPU·s)")
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(suite_labels)
    ax_d.grid(axis="y", linestyle="--", alpha=0.4)
    ax_d.legend(loc="upper left", ncol=2, framealpha=0.92, fontsize=7.4)

    for r in range(2):
        for c in range(2):
            overlaps = check_text_overlaps(fig, axes[r, c], padding=0.5)
            if overlaps:
                logger.debug("Minor text proximity in Fig 24 [%d,%d]: %s", r, c, overlaps[:2])

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("[✓] Saved Figure 24: %s", out_path)


def plot_figure_25_spatial_routing_comparison(
    matrix: dict[str, dict[str, dict[str, Any]]],
    out_path: Path,
) -> None:
    """Generate Figure 25: 2x2 Spatial Routing Comparison Across Workload Tiers 7, 14, 21, 28 (16x11 in, 300 dpi)."""
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.0), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    plt.subplots_adjust(hspace=0.32, wspace=0.22, top=0.90, bottom=0.08, left=0.07, right=0.97)

    fig.suptitle(
        "Spatial Routing & Placement Scalability Across UE Workload Tiers (7, 14, 21, 28 Concurrent UEs)",
        fontsize=13.5,
        fontweight="bold",
        y=0.965,
    )

    curve_styles: list[tuple[str, str, str, str, str, str, float]] = [
        ("envoy_spillover", "baseline", "Spillover — Baseline (gpu_hpa)", "#3b82f6", "--", "o", 2.0),
        ("envoy_spillover", "proposed", "Spillover — Proposed (adaptive)", "#1d4ed8", "-", "s", 2.5),
        ("envoy_roundrobin", "baseline", "Round-Robin — Baseline (gpu_hpa)", "#10b981", "--", "^", 2.0),
        ("envoy_roundrobin", "proposed", "Round-Robin — Proposed (adaptive)", "#047857", "-", "D", 2.5),
        ("envoy_local", "baseline", "Strict Locality — Baseline (gpu_hpa)", "#ef4444", "--", "X", 2.0),
        ("envoy_local", "proposed", "Strict Locality — Proposed (adaptive)", "#b91c1c", "-", "P", 2.5),
    ]

    ax_a = axes[0, 0]
    ax_b = axes[0, 1]
    ax_c = axes[1, 0]
    ax_d = axes[1, 1]

    for s_key, p_key, label, color, ls, marker, lw in curve_styles:
        run_data = matrix.get(s_key, {}).get(p_key, {})
        tiers_dict = run_data.get("tiers", {})

        gp_vals = [tiers_dict.get(str(wl), {}).get("strict_goodput_pct", 0.0) for wl in TIERS]
        viol_vals = [tiers_dict.get(str(wl), {}).get("all_req_rtt_slo_violation_pct", 100.0) for wl in TIERS]
        jains_vals = [tiers_dict.get(str(wl), {}).get("jains_fairness_index", 0.0) for wl in TIERS]
        pods_vals = [tiers_dict.get(str(wl), {}).get("mean_active_pods", 0.0) for wl in TIERS]

        common_kw = dict(
            color=color, linestyle=ls, marker=marker, linewidth=lw,
            markersize=7.0, label=label, alpha=0.92,
        )
        ax_a.plot(TIERS, gp_vals, **common_kw)
        ax_b.plot(TIERS, viol_vals, **common_kw)
        ax_c.plot(TIERS, jains_vals, **common_kw)
        ax_d.plot(TIERS, pods_vals, **common_kw)

    # Panel A styling
    ax_a.set_title("(a) Strict Joint Goodput Rate (%) vs. UE Workload Tier", fontweight="bold", pad=10)
    ax_a.set_xlabel("Offered Workload Tier (Concurrent UEs)")
    ax_a.set_ylabel("Strict Goodput Rate (TTFT≤1s & RTT≤3s) [%]")
    ax_a.set_xticks(TIERS)
    ax_a.set_ylim(-4, 108)
    ax_a.grid(True, linestyle="--", alpha=0.45)
    ax_a.legend(loc="lower left", framealpha=0.92, fontsize=7.8)

    # Panel B styling
    ax_b.set_title("(b) All-Request RTT-SLO Violation Rate (%) vs. UE Workload Tier", fontweight="bold", pad=10)
    ax_b.set_xlabel("Offered Workload Tier (Concurrent UEs)")
    ax_b.set_ylabel("All-Request RTT-SLO Violation Rate (incl. 503/Timeout) [%]")
    ax_b.set_xticks(TIERS)
    ax_b.set_ylim(-4, 108)
    ax_b.grid(True, linestyle="--", alpha=0.45)
    ax_b.legend(loc="upper left", framealpha=0.92, fontsize=7.8)

    # Dynamic callout on Panel B for Tier 7 crossover vs Tier 28
    sp_b_t7 = matrix["envoy_spillover"]["baseline"]["tiers"]["7"]["all_req_rtt_slo_violation_pct"]
    sp_p_t7 = matrix["envoy_spillover"]["proposed"]["tiers"]["7"]["all_req_rtt_slo_violation_pct"]
    ax_b.annotate(
        f"Tier 7 Low-Load Crossover:\nSpillover Base {sp_b_t7:.1f}% vs. Prop {sp_p_t7:.1f}%",
        xy=(7, sp_p_t7),
        xytext=(11.5, min(92.0, sp_p_t7 + 22.0)),
        ha="center", va="bottom",
        fontsize=7.6, fontweight="bold", color="#1e3a8a",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#eff6ff", edgecolor="#3b82f6", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.0),
    )

    # Panel C styling
    ax_c.set_title("(c) Per-UE Jain's Fairness Index (Strict Goodput) vs. UE Tier", fontweight="bold", pad=10)
    ax_c.set_xlabel("Offered Workload Tier (Concurrent UEs)")
    ax_c.set_ylabel("Jain's Fairness Index J ∈ [0, 1]")
    ax_c.set_xticks(TIERS)
    ax_c.set_ylim(-0.05, 1.08)
    ax_c.grid(True, linestyle="--", alpha=0.45)
    ax_c.legend(loc="lower left", framealpha=0.92, fontsize=7.8)

    # Panel D styling
    ax_d.set_title("(d) Mean Active Inference Pods (ready_replicas) vs. UE Tier", fontweight="bold", pad=10)
    ax_d.set_xlabel("Offered Workload Tier (Concurrent UEs)")
    ax_d.set_ylabel("Mean Active Pods (Replicas)")
    ax_d.set_xticks(TIERS)
    ax_d.set_ylim(0.5, 3.45)
    ax_d.axhline(3.0, color="#64748b", linestyle=":", linewidth=1.2, label="Cluster Replica Cap (3 Pods)")
    ax_d.grid(True, linestyle="--", alpha=0.45)
    ax_d.legend(loc="lower right", framealpha=0.92, fontsize=7.8)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("[✓] Saved Figure 25: %s", out_path)


def generate_latex_tables(
    matrix: dict[str, dict[str, dict[str, Any]]],
    slo_penalty_ms: float,
) -> str:
    """Build two publication-grade LaTeX table* environments with neutral, factual captions."""
    lines: list[str] = [
        "% Auto-generated by test/scripts/legacy_plotters/plot_thesis_cross_suite_matrix.py",
        "% Do not edit manually; values are computed directly from raw request CSVs and telemetry JSONLs.",
        "",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Cross-suite request disposition, all-request SLO compliance (counting HTTP 503 and transport timeouts as non-compliant), admitted response-time percentiles, and penalty-adjusted offered P90 sensitivity ($\\text{SLO\\_PENALTY\\_MS} = "
        + f"{slo_penalty_ms:,.0f}"
        + "$\\,ms) across routing mechanisms and placement policies.}",
        "\\label{tab:thesis_2x3_slo_goodput}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llrrrrrrrrrr}",
        "\\toprule",
        "Routing Suite & Placement Policy & Offered & Admitted (200) & Shed (503) & Timeout (0) & All-Req RTT Pass (\\%) & All-Req TTFT Pass (\\%) & Joint Goodput Reqs (\\%) & Admitted TTFT P50/P90 (ms) & Admitted RTT P50/P90 (ms) & Penalty Offered RTT P90 (ms) \\\\",
        "\\midrule",
    ]

    for s_key, s_short, _ in SUITES:
        for p_dir, p_key, p_label in POLICIES:
            m = matrix[s_key][p_key]
            ttft_pair = (
                "Outage (0 adm.)"
                if m["admitted_200"] == 0
                else f"{m['admitted_ttft_p50_ms']:,.1f} / {m['admitted_ttft_p90_ms']:,.1f}"
            )
            rtt_pair = (
                "Outage (0 adm.)"
                if m["admitted_200"] == 0
                else f"{m['admitted_rtt_p50_ms']:,.1f} / {m['admitted_rtt_p90_ms']:,.1f}"
            )
            row = (
                f"{s_short} & {p_label.replace('_', '\\_')} & "
                f"{m['offered_reqs']:,} & {m['admitted_200']:,} ({m['admission_pct']:.1f}\\%) & "
                f"{m['shed_503']:,} & {m['timeout_0']:,} & "
                f"{m['all_req_rtt_slo_pass_pct']:.2f}\\% & "
                f"{m['all_req_ttft_slo_pass_pct']:.2f}\\% & "
                f"{m['strict_goodput_reqs']:,} ({m['strict_goodput_pct']:.2f}\\%) & "
                f"{ttft_pair} & {rtt_pair} & "
                f"{m['effective_offered_rtt_p90_ms']:,.1f} \\\\"
            )
            lines.append(row)
        lines.append("\\midrule")

    if lines[-1] == "\\midrule":
        lines[-1] = "\\bottomrule"

    lines.extend([
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
        "",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Cross-suite telemetry compute resource integrals, per-UE Jain's fairness index (strict goodput), and inter-site backhaul traffic across routing mechanisms and placement policies.}",
        "\\label{tab:thesis_2x3_resource_integrals}",
        "\\begin{tabular}{llrrrrrrr}",
        "\\toprule",
        "Routing Suite & Placement Policy & Mean Active Pods & Active-Pod-Seconds (pod$\\cdot$s) & GPU-Util-Seconds (GPU$\\cdot$s) & Active-Node-Seconds (node$\\cdot$s) & Jain's Fairness (Overall) & Jain's Fairness (Tier Mean) & Backhaul Traffic (MB) \\\\",
        "\\midrule",
    ])

    for s_key, s_short, _ in SUITES:
        for p_dir, p_key, p_label in POLICIES:
            m = matrix[s_key][p_key]
            row = (
                f"{s_short} & {p_label.replace('_', '\\_')} & "
                f"{m['mean_active_pods']:.3f} & "
                f"{m['active_pod_seconds']:,.1f} & "
                f"{m['gpu_util_seconds']:,.1f} & "
                f"{m['active_node_seconds']:,.1f} & "
                f"{m['jains_fairness_index']:.4f} & "
                f"{m['jains_fairness_mean_tiers']:.4f} & "
                f"{m['backhaul_traffic_mb']:,.2f} \\\\"
            )
            lines.append(row)
        lines.append("\\midrule")

    if lines[-1] == "\\midrule":
        lines[-1] = "\\bottomrule"

    lines.extend([
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ])
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate cross-suite 2x3 thesis evaluation figures, JSON summary, and LaTeX tables."
    )
    parser.add_argument(
        "--benchmark-root",
        "--results-dir",
        dest="benchmark_root",
        type=Path,
        default=Path("test/results/unified_benchmark"),
        help="Root directory containing envoy_spillover, envoy_roundrobin, and envoy_local subdirectories.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for generated figures, JSON, and LaTeX tables (defaults to --benchmark-root).",
    )
    parser.add_argument(
        "--slo-penalty-ms",
        type=float,
        default=30000.0,
        help="Fixed penalty latency (ms) assigned to non-200 requests for effective offered latency sensitivity.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    benchmark_root: Path = args.benchmark_root
    out_dir: Path = args.out_dir if args.out_dir is not None else benchmark_root
    out_dir.mkdir(parents=True, exist_ok=True)

    matrix: dict[str, dict[str, dict[str, Any]]] = {}
    for suite_key, suite_short, _ in SUITES:
        matrix[suite_key] = {}
        suite_dir = benchmark_root / suite_key
        if not suite_dir.exists():
            logger.warning("Suite directory missing: %s (populating zeroed defaults)", suite_dir)
        for policy_dir_name, policy_key, _ in POLICIES:
            run_dir = suite_dir / policy_dir_name
            metrics = evaluate_run(
                suite_key=suite_key,
                policy_dir_name=policy_dir_name,
                policy_key=policy_key,
                run_dir=run_dir,
                slo_penalty_ms=float(args.slo_penalty_ms),
            )
            matrix[suite_key][policy_key] = metrics
            logger.info(
                "[%s | %s] offered=%d admitted=%d (%.1f%%) rtt_slo_pass=%.2f%% goodput=%d (%.2f%%) mean_pods=%.3f pod_s=%.1f gpu_s=%.1f",
                suite_key,
                policy_key,
                metrics["offered_reqs"],
                metrics["admitted_200"],
                metrics["admission_pct"],
                metrics["all_req_rtt_slo_pass_pct"],
                metrics["strict_goodput_reqs"],
                metrics["strict_goodput_pct"],
                metrics["mean_active_pods"],
                metrics["active_pod_seconds"],
                metrics["gpu_util_seconds"],
            )

    fig24_path = out_dir / "24_cross_suite_master_dashboard.png"
    fig25_path = out_dir / "25_spatial_routing_comparison.png"
    json_path = out_dir / "thesis_2x3_evaluation_summary.json"
    tex_path = out_dir / "thesis_2x3_evaluation_tables.tex"

    plot_figure_24_master_dashboard(matrix, fig24_path, slo_penalty_ms=float(args.slo_penalty_ms))
    plot_figure_25_spatial_routing_comparison(matrix, fig25_path)

    summary_payload = {
        "benchmark_root": str(benchmark_root),
        "slo_penalty_ms": float(args.slo_penalty_ms),
        "rtt_slo_threshold_ms": RTT_SLO_MS,
        "ttft_slo_threshold_ms": TTFT_SLO_MS,
        "suites": matrix,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)
    logger.info("[✓] Saved JSON summary: %s", json_path)

    tex_content = generate_latex_tables(matrix, slo_penalty_ms=float(args.slo_penalty_ms))
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(tex_content)
    logger.info("[✓] Saved LaTeX tables: %s", tex_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
