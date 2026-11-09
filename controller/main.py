#!/usr/bin/env python3
"""Entry point for the Two-Tier 5G MEC Custom Placement & Scaling Controller."""

from __future__ import annotations

import argparse
from datetime import datetime
import logging
import os
import time

from config.settings import (
    ControllerSettings,
    KubernetesSettings,
    LMCacheSettings,
    PrometheusSettings,
    ResourceWeights,
    SaturationThresholds,
)
from engine.filters.capacity_filter import CapacityFilter
from engine.filters.latency_filter import LatencyFilter
from engine.models import ClusterState, Node, PlacementResult, ResourceVector, Workload
from engine.pipeline import DecisionPipeline, TargetSelector
from engine.policies import (
    AdaptiveGuardedPolicy,
    BasePolicy,
    ConcurrencyPolicy,
    GPUHpaPolicy,
    PolicyDecision,
    PureRatioPolicy,
    StaticPolicy,
)
from engine.scorers.resource_headroom_scorer import ResourceHeadroomScorer
from engine.scorers.traffic_locality_scorer import TrafficLocalityScorer
from orchestrator.k8s_client import ActuationResult, KubernetesPlacementClient
from orchestrator.kv_migrator import LMCacheKVMigrator
from telemetry.base import MetricCollector
from telemetry.mobility_collector import MobilityCollector, MobilityMetricsSnapshot
from telemetry.prometheus_collector import PrometheusNodeCollector
from telemetry.slo_collector import SLOCollector, SLOMetricsSnapshot

logger = logging.getLogger("mec-placement-controller")


class MECPlacementController:
    """Closed-loop controller wiring Collectors -> Policy / Pipeline -> K8sActuator."""

    def __init__(
        self,
        settings: ControllerSettings,
        node_collector: MetricCollector[list[Node]],
        pipeline: DecisionPipeline,
        k8s_client: KubernetesPlacementClient,
        policy: BasePolicy | None = None,
        slo_collector: MetricCollector[SLOMetricsSnapshot] | None = None,
        mobility_collector: MetricCollector[MobilityMetricsSnapshot] | None = None,
        scaling_only: bool = False,
    ) -> None:
        self._settings = settings
        self._node_collector = node_collector
        self._pipeline = pipeline
        self._k8s_client = k8s_client
        self._policy = policy
        self._scaling_only = scaling_only
        self._slo_collector = slo_collector or SLOCollector(settings=settings.prometheus)
        self._mobility_collector = mobility_collector or MobilityCollector(
            settings=settings.prometheus
        )

    def reconcile_once(
        self,
        workload: Workload,
        iteration: int | None = None,
        poll_interval: float | None = None,
        print_summary: bool = False,
    ) -> tuple[PolicyDecision | PlacementResult, ActuationResult | None]:
        """Run one closed-loop placement & scaling evaluation and actuate if required."""
        # 1. Collect infrastructure, SLO, and mobility telemetry
        nodes = self._node_collector.collect()
        slo_snapshot = self._slo_collector.collect()
        mobility_snapshot = self._mobility_collector.collect()

        # 2. If a Scaling & Placement Policy is configured, execute policy evaluation
        if self._policy is not None:
            ready_reps, pending_reps, desired_reps = (
                self._k8s_client.get_deployment_replica_status(
                    deployment_name=workload.name,
                    namespace=workload.namespace,
                )
            )

            actual_pod_nodes = self._k8s_client.get_deployment_pod_nodes(
                deployment_name=workload.name,
                namespace=workload.namespace,
            )

            cluster_state = ClusterState.from_nodes(
                nodes=nodes,
                slo_metrics=slo_snapshot.raw,
                mobility_metrics=mobility_snapshot.raw,
            )

            policy_decision = self._policy.evaluate(
                cluster_state=cluster_state,
                workload=workload,
                slo_snapshot=slo_snapshot,
                mobility_snapshot=mobility_snapshot,
                current_replicas=ready_reps,
                pending_replicas=pending_reps,
                current_nodes=actual_pod_nodes,
            )

            # Check if Kubernetes mutation is needed
            scale_needed = policy_decision.scale_direction != "NONE"
            cold_start = desired_reps == 0 and policy_decision.target_replicas > 0
            replicas_mismatched = desired_reps != policy_decision.target_replicas
            placement_needed = (
                not self._scaling_only
                and bool(policy_decision.target_nodes)
                and set(actual_pod_nodes) != set(policy_decision.target_nodes)
                and pending_reps == 0
            )
            deschedule_needed = (
                not self._scaling_only
                and bool(policy_decision.deschedule_nodes)
                and pending_reps == 0
            )
            mutation_needed = (
                scale_needed
                or cold_start
                or replicas_mismatched
                or placement_needed
                or deschedule_needed
            )

            # Print decision dashboard table BEFORE actuation begins so the operator
            # immediately sees why a migration, scaling, or placement decision was made.
            if print_summary:
                print_policy_decision_summary(
                    decision=policy_decision,
                    actuation=None,
                    iteration=iteration,
                    poll_interval=poll_interval,
                    is_pending_actuation=mutation_needed,
                )

            if mutation_needed:
                if self._scaling_only:
                    actuation = self._k8s_client.patch_replica_count(
                        workload=workload,
                        target_replicas=policy_decision.target_replicas,
                    )
                else:
                    actuation = self._k8s_client.actuate_policy_decision(
                        workload=workload,
                        target_replicas=policy_decision.target_replicas,
                        target_nodes=policy_decision.target_nodes,
                        scale_direction=policy_decision.scale_direction,
                        deschedule_nodes=policy_decision.deschedule_nodes,
                        node_scores=policy_decision.node_scores,
                    )
                if print_summary and actuation is not None:
                    print_actuation_outcome(actuation)
            else:
                actuation = None

            # Capture telemetry snapshot for experimental plotting
            pod_counts = {node.name: actual_pod_nodes.count(node.name) for node in nodes}
            active_m = getattr(slo_snapshot, "active_metric", "rtt")
            p90_active = round(float(getattr(slo_snapshot, "p90_latency_ms", 0.0)), 1)
            rtt_p90 = round(float(getattr(slo_snapshot, "rtt_p90_ms", p90_active if active_m == "rtt" else 0.0)), 1)
            ttft_p90 = round(float(getattr(slo_snapshot, "ttft_p90_ms", p90_active if active_m == "ttft" else 0.0)), 1)
            rtt_p50 = round(float(getattr(slo_snapshot, "rtt_p50_ms", 0.0)), 1)
            ttft_p50 = round(float(getattr(slo_snapshot, "ttft_p50_ms", 0.0)), 1)

            self._last_snapshot = {
                "timestamp": time.time(),
                "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "workload": workload.name,
                "namespace": workload.namespace,
                "ready_replicas": ready_reps,
                "pending_replicas": pending_reps,
                "desired_replicas": desired_reps,
                "actual_pod_nodes": actual_pod_nodes,
                "pods_per_node": pod_counts,
                "nodes": {
                    node.name: {
                        "gpu_util_pct": round(float(node.gpu_utilization * 100.0), 1),
                        "gpu_cores_used": round(float(node.used.gpu), 1),
                        "gpu_cores_total": round(float(node.capacity.gpu), 1),
                        "vram_used_gb": round(float(node.used.vram), 2),
                        "vram_total_gb": round(float(node.capacity.vram), 2),
                        "cpu_cores_used": round(float(node.used.cpu), 2),
                        "cpu_cores_total": round(float(node.capacity.cpu), 1),
                        "ram_used_gb": round(float(node.used.ram), 2),
                        "ram_total_gb": round(float(node.capacity.ram), 1),
                        "active_pods": pod_counts.get(node.name, 0),
                    }
                    for node in nodes
                },
                "slo": {
                    "active_metric": active_m,
                    "p90_ms": p90_active,
                    "rtt_p90_ms": rtt_p90,
                    "rtt_p50_ms": rtt_p50,
                    "ttft_p90_ms": ttft_p90,
                    "ttft_p50_ms": ttft_p50,
                    "inflight": int(getattr(slo_snapshot, "active_inflight_requests", 0)),
                },
                "mobility": {
                    g: round(float(val), 2) for g, val in getattr(mobility_snapshot, "gnb_arrival_rates", {}).items()
                },
                "mobility_details": {
                    "total_lambda": mobility_snapshot.total_lambda,
                    "traffic_shares": mobility_snapshot.traffic_shares,
                    "node_arrival_rates": mobility_snapshot.node_arrival_rates_lambda,
                    "recording_rule_values": mobility_snapshot.raw.get("gnb_lambda", []),
                },
                "decision": {
                    "policy": policy_decision.policy_name,
                    "active_metric": active_m,
                    "scale_direction": policy_decision.scale_direction,
                    "target_replicas": policy_decision.target_replicas,
                    "target_nodes": policy_decision.target_nodes,
                    "scale_reason": policy_decision.scale_reason,
                    "placement_reason": policy_decision.placement_reason,
                    "latency_ratio": round(float(policy_decision.latency_ratio), 2),
                },
            }

            return policy_decision, actuation

        # 3. Fallback to Stage 1 (Filtering) -> Stage 2 (Scoring) -> Target Selection
        try:
            actual_pod_nodes = self._k8s_client.get_deployment_pod_nodes(
                deployment_name=workload.name,
                namespace=workload.namespace,
            )
        except Exception:
            actual_pod_nodes = []

        eval_workload = workload
        if actual_pod_nodes and not workload.current_node:
            from dataclasses import replace

            eval_workload = replace(workload, current_node=actual_pod_nodes[0])

        decision = self._pipeline.evaluate(
            nodes=nodes,
            workload=eval_workload,
            slo_metrics=slo_snapshot.raw,
            mobility_metrics=mobility_snapshot.raw,
        )

        if not decision.feasible or decision.selected_node is None:
            logger.warning(
                "Placement skipped for '%s/%s': %s",
                workload.namespace,
                workload.name,
                decision.reason,
            )
            actuation = None
            if print_summary:
                print_decision_summary(decision, actuation=None)
        elif not decision.rescheduled:
            logger.info(
                "No placement mutation needed for '%s/%s': %s",
                workload.namespace,
                workload.name,
                decision.reason,
            )
            actuation = None
            if print_summary:
                print_decision_summary(decision, actuation=None)
        else:
            if print_summary:
                print_decision_summary(decision, actuation=None)
            actuation = self._k8s_client.place_workload(
                workload=workload,
                target_node=decision.selected_node.name,
            )
            if print_summary and actuation is not None:
                print_actuation_outcome(actuation)

        # Record pipeline snapshot
        try:
            actual_pod_nodes = self._k8s_client.get_deployment_pod_nodes(
                deployment_name=workload.name,
                namespace=workload.namespace,
            )
        except Exception:
            actual_pod_nodes = [decision.selected_node.name] if decision.selected_node else []

        pod_counts = {node.name: actual_pod_nodes.count(node.name) for node in nodes}
        active_m = getattr(slo_snapshot, "active_metric", "rtt")
        p90_active = round(float(getattr(slo_snapshot, "p90_latency_ms", 0.0)), 1)
        rtt_p90 = round(float(getattr(slo_snapshot, "rtt_p90_ms", p90_active if active_m == "rtt" else 0.0)), 1)
        ttft_p90 = round(float(getattr(slo_snapshot, "ttft_p90_ms", p90_active if active_m == "ttft" else 0.0)), 1)
        rtt_p50 = round(float(getattr(slo_snapshot, "rtt_p50_ms", 0.0)), 1)
        ttft_p50 = round(float(getattr(slo_snapshot, "ttft_p50_ms", 0.0)), 1)

        self._last_snapshot = {
            "timestamp": time.time(),
            "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "workload": workload.name,
            "namespace": workload.namespace,
            "ready_replicas": len(actual_pod_nodes),
            "pending_replicas": 0,
            "desired_replicas": len(actual_pod_nodes),
            "actual_pod_nodes": actual_pod_nodes,
            "pods_per_node": pod_counts,
            "nodes": {
                node.name: {
                    "gpu_util_pct": round(float(node.gpu_utilization * 100.0), 1),
                    "gpu_cores_used": round(float(node.used.gpu), 1),
                    "gpu_cores_total": round(float(node.capacity.gpu), 1),
                    "vram_used_gb": round(float(node.used.vram), 2),
                    "vram_total_gb": round(float(node.capacity.vram), 2),
                    "cpu_cores_used": round(float(node.used.cpu), 2),
                    "cpu_cores_total": round(float(node.capacity.cpu), 1),
                    "ram_used_gb": round(float(node.used.ram), 2),
                    "ram_total_gb": round(float(node.capacity.ram), 1),
                    "active_pods": pod_counts.get(node.name, 0),
                }
                for node in nodes
            },
            "slo": {
                "active_metric": active_m,
                "p90_ms": p90_active,
                "rtt_p90_ms": rtt_p90,
                "rtt_p50_ms": rtt_p50,
                "ttft_p90_ms": ttft_p90,
                "ttft_p50_ms": ttft_p50,
                "inflight": int(getattr(slo_snapshot, "active_inflight_requests", 0)),
            },
            "mobility": {
                g: round(float(val), 2) for g, val in getattr(mobility_snapshot, "gnb_arrival_rates", {}).items()
            },
            "decision": {
                "policy": "pipeline",
                "active_metric": active_m,
                "scale_direction": "NONE",
                "target_replicas": len(actual_pod_nodes),
                "target_nodes": [decision.selected_node.name] if decision.selected_node else [],
                "scale_reason": decision.reason,
                "latency_ratio": 1.0,
            },
        }

        return decision, actuation

    def deschedule_worst(self, workload: Workload) -> ActuationResult:
        """On-demand descheduler run: Identify and terminate the pod on the lowest-scoring node."""
        nodes = self._node_collector.collect()
        slo_snapshot = self._slo_collector.collect()
        mobility_snapshot = self._mobility_collector.collect()

        actual_pod_nodes = self._k8s_client.get_deployment_pod_nodes(
            deployment_name=workload.name,
            namespace=workload.namespace,
        )
        ready_reps, pending_reps, desired_reps = self._k8s_client.get_deployment_replica_status(
            deployment_name=workload.name,
            namespace=workload.namespace,
        )

        cluster_state = ClusterState.from_nodes(
            nodes=nodes,
            slo_metrics=slo_snapshot.raw,
            mobility_metrics=mobility_snapshot.raw,
        )

        if self._policy is not None:
            decision = self._policy.evaluate(
                cluster_state=cluster_state,
                workload=workload,
                slo_snapshot=slo_snapshot,
                mobility_snapshot=mobility_snapshot,
                current_replicas=ready_reps,
                pending_replicas=pending_reps,
                current_nodes=actual_pod_nodes,
            )
            node_scores = decision.node_scores
            deschedule_nodes = decision.deschedule_nodes
            target_nodes = decision.target_nodes
        else:
            node_scores = {}
            for node in cluster_state.nodes:
                if node.capacity.gpu > 0 and node.is_ready:
                    r_cpu = node.available.cpu / max(1.0, node.capacity.cpu)
                    r_gpu = node.available.gpu / max(1.0, node.capacity.gpu)
                    node_scores[node.name] = round(0.5 * r_cpu + 0.5 * r_gpu, 3)
            sorted_nodes = sorted(node_scores.keys(), key=lambda n: node_scores.get(n, 0.0))
            deschedule_nodes = sorted_nodes[:1]
            target_nodes = sorted_nodes[1:]

        logger.info(
            "[DESCHEDULER] Active pods on: %s. Node scores: %s. Descheduling candidate: %s",
            actual_pod_nodes,
            node_scores,
            deschedule_nodes,
        )

        actuation = self._k8s_client.deschedule_worst_pod(
            deployment_name=workload.name,
            namespace=workload.namespace,
            node_scores=node_scores,
            target_nodes=target_nodes,
            deschedule_nodes=deschedule_nodes,
        )

        if actuation.success and desired_reps > 1:
            self._k8s_client.scale_deployment_replicas(
                deployment_name=workload.name,
                replicas=desired_reps - 1,
                namespace=workload.namespace,
            )

        return actuation

    def run_loop(
        self,
        workload: Workload,
        max_iterations: int | None = None,
        telemetry_file: str | None = None,
    ) -> None:
        """Run the continuous closed-loop automation cycle."""
        iteration = 0
        telemetry_path = None
        if telemetry_file:
            from pathlib import Path
            telemetry_path = Path(telemetry_file)
            telemetry_path.parent.mkdir(parents=True, exist_ok=True)
            logger.info("Recording cluster telemetry and pod placement to: %s", telemetry_path)

        detected_node = workload.current_node or self._k8s_client.get_current_deployment_node(
            deployment_name=workload.name,
            namespace=workload.namespace,
        )
        current_workload = Workload(
            name=workload.name,
            namespace=workload.namespace,
            requests=workload.requests,
            current_node=detected_node,
            target_kind=workload.target_kind,
            max_latency_ms=workload.max_latency_ms,
            associated_gnb_id=workload.associated_gnb_id,
            kv_session_id=workload.kv_session_id,
        )

        while max_iterations is None or iteration < max_iterations:
            iteration += 1
            logger.info("=== Control Loop Iteration #%d ===", iteration)
            decision, actuation = self.reconcile_once(
                current_workload,
                iteration=iteration,
                poll_interval=self._settings.poll_interval_seconds,
                print_summary=True,
            )

            # Persist cluster telemetry and pod placement to JSONL
            if telemetry_path and getattr(self, "_last_snapshot", None):
                import json
                snapshot = dict(self._last_snapshot)
                snapshot["iteration"] = iteration
                telemetry_path.parent.mkdir(parents=True, exist_ok=True)
                with open(telemetry_path, "a", encoding="utf-8") as tf:
                    tf.write(json.dumps(snapshot) + "\n")

            if isinstance(decision, PolicyDecision):
                if (
                    decision.target_nodes
                    and (actuation is None or actuation.success)
                ):
                    current_workload = Workload(
                        name=current_workload.name,
                        namespace=current_workload.namespace,
                        requests=current_workload.requests,
                        current_node=decision.target_nodes[0],
                        target_kind=current_workload.target_kind,
                    )
            else:
                if (
                    decision.feasible
                    and decision.selected_node is not None
                    and decision.rescheduled
                    and (actuation is None or actuation.success)
                ):
                    current_workload = Workload(
                        name=current_workload.name,
                        namespace=current_workload.namespace,
                        requests=current_workload.requests,
                        current_node=decision.selected_node.name,
                        target_kind=current_workload.target_kind,
                    )

            if max_iterations is not None and iteration >= max_iterations:
                break
            time.sleep(self._settings.poll_interval_seconds)


def build_default_controller(
    settings: ControllerSettings | None = None,
    mock_nodes: list[Node] | None = None,
    policy: BasePolicy | None = None,
    metric_mode: str = "rtt",
    scaling_only: bool = False,
) -> MECPlacementController:
    """Wire controller dependencies; scaling_only suppresses placement actuation."""
    cfg = settings or ControllerSettings(metric_mode=metric_mode)
    active_metric = getattr(cfg, "metric_mode", metric_mode)

    node_collector = PrometheusNodeCollector(
        settings=cfg.prometheus,
        mock_nodes=mock_nodes,
    )
    slo_collector = (
        SLOCollector(mock_snapshot=SLOMetricsSnapshot(), metric_mode=active_metric)
        if mock_nodes is not None
        else SLOCollector(settings=cfg.prometheus, metric_mode=active_metric,
                          collect_vllm_demand=isinstance(policy, ConcurrencyPolicy))
    )
    mobility_collector = (
        MobilityCollector(mock_snapshot=MobilityMetricsSnapshot())
        if mock_nodes is not None
        else MobilityCollector(settings=cfg.prometheus)
    )

    capacity_filter = CapacityFilter(thresholds=cfg.thresholds)
    latency_filter = LatencyFilter(enabled=False)

    resource_scorer = ResourceHeadroomScorer(weights=cfg.weights)
    locality_scorer = TrafficLocalityScorer()

    target_selector = TargetSelector(
        reschedule_improvement_factor=cfg.reschedule_improvement_factor
    )

    pipeline = (
        DecisionPipeline(target_selector=target_selector)
        .register_filter(capacity_filter)
        .register_filter(latency_filter)
        .register_scorer(resource_scorer, weight=cfg.resource_scorer_weight)
        .register_scorer(locality_scorer, weight=cfg.locality_scorer_weight)
    )

    kv_migrator = (
        LMCacheKVMigrator(settings=cfg.lmcache) if cfg.lmcache.enabled else None
    )
    k8s_client = KubernetesPlacementClient(
        settings=cfg.kubernetes, kv_migrator=kv_migrator
    )

    return MECPlacementController(
        settings=cfg,
        node_collector=node_collector,
        pipeline=pipeline,
        k8s_client=k8s_client,
        policy=policy,
        slo_collector=slo_collector,
        mobility_collector=mobility_collector,
        scaling_only=scaling_only,
    )


import textwrap


def _format_row(cols: list[str], widths: list[int]) -> str:
    cells = [f" {c[:w-2]:<{w-2}} " for c, w in zip(cols, widths)]
    return "│" + "│".join(cells) + "│"


def _format_divider(
    widths: list[int], left: str = "├", mid: str = "┼", right: str = "┤", fill: str = "─"
) -> str:
    return left + mid.join(fill * w for w in widths) + right


def _box_line(content: str, width: int = 94, subsequent_indent: str = "    ") -> str:
    avail = width - 2
    if not content:
        return f"│ {'':<{avail}} │"
    lines = textwrap.wrap(content, width=avail, subsequent_indent=subsequent_indent)
    if not lines:
        return f"│ {'':<{avail}} │"
    return "\n".join(f"│ {line:<{avail}} │" for line in lines)


def print_policy_decision_summary(
    decision: PolicyDecision,
    actuation: ActuationResult | None = None,
    iteration: int | None = None,
    poll_interval: float | None = None,
    is_pending_actuation: bool = False,
) -> None:
    """Render a structured, dashboard-styled terminal report for policy decisions."""
    W = 94  # Inner width between borders (Total width = 96)
    top_b = "┌" + ("─" * W) + "┐"
    div_b = "├" + ("─" * W) + "┤"
    bot_b = "└" + ("─" * W) + "┘"
    m = decision.metrics

    print("\n" + top_b)
    title = f"MEC AUTONOMOUS PLACEMENT CONTROLLER  •  [{decision.policy_name.upper()}]"
    print(_box_line(f"{title:^{W-2}}"))
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    iter_label = f"Iteration: #{iteration}" if iteration is not None else "Cycle: Standalone"
    int_label = f"Poll Interval: {poll_interval:.1f}s" if poll_interval else "Evaluation: Single"
    meta_str = f"{iter_label}  •  Time: {now_str}  •  {int_label}"
    print(_box_line(f"{meta_str:^{W-2}}"))
    print(div_b)

    # 1. Real-time Telemetry & SLO Status (2-column layout: widths [46, 47])
    w_stat = [46, 47]
    p90 = m.get("p90_ms", 0.0)
    slo = m.get("slo_target_ms", 3000.0)
    ratio = decision.latency_ratio
    active_m = m.get("active_metric", "rtt").upper()
    rtt_p90 = m.get("rtt_p90_ms", 0.0)
    ttft_p90 = m.get("ttft_p90_ms", 0.0)

    if decision.policy_name == "gpu-hpa":
        avg_gpu = m.get("avg_gpu_util_pct", 0.0)
        tgt_gpu = m.get("target_gpu_util_pct", 80.0)
        tol = m.get("tolerance", 0.10)
        gpu_badge = "[OK]" if ratio <= (1.0 + tol) else "[HPA TRIGGER]"
        metric_str = f"GPU Target : {avg_gpu:.1f}/{tgt_gpu:.0f}% [{ratio:.2f}x] {gpu_badge}"
    elif decision.policy_name == "concurrency-only":
        demand = m.get("vllm_outstanding_requests")
        metric_str = f"vLLM demand    : {demand:g}" if m.get("demand_valid") else "vLLM demand    : unavailable"
    else:
        slo_badge = "[OK]" if ratio <= 1.0 else "[SLO VIOLATION]"
        metric_str = f"SLO ({active_m}) : {p90:.1f}/{slo:.0f}ms [{ratio:.2f}x] {slo_badge}"

    inflight = m.get("inflight_total", 0)
    lam = m.get("total_lambda", 0.0)
    traffic_str = f"Traffic Influx : {lam:.1f} req/s ({inflight} in-flight)"

    mu_hat = m.get("mu_hat_rps", decision.estimated_mu_rps)
    knee = m.get("n_knee_per_replica", 0.0)
    model_str = f"Est Capacity   : {mu_hat:.1f} req/s (N_knee={knee:.1f})"
    if decision.policy_name == "concurrency-only":
        traffic_str = "Running + waiting (vLLM only)"
        model_str = f"Safe / replica : {m.get('n_safe_per_replica', 0):g}"

    pend_suffix = f" ({decision.pending_replicas} Pend)" if decision.pending_replicas > 0 else ""
    rep_str = f"Replica State  : {decision.current_replicas} Ready{pend_suffix} -> {decision.target_replicas} [{decision.scale_direction}]"

    print(_format_row([metric_str, traffic_str], w_stat))
    print(_format_row([model_str, rep_str], w_stat))

    if rtt_p90 > 0 or ttft_p90 > 0:
        telemetry_detail = f"Latency Split  : TTFT={ttft_p90:.1f}ms | RTT={rtt_p90:.1f}ms"
        active_indicator = f"Active Metric  : {active_m} against SLO ({slo:.0f}ms)"
        print(_format_row([telemetry_detail, active_indicator], w_stat))
    print(div_b)

    # 2. Hardware Telemetry & Baseline Headroom Table
    node_breakdowns = m.get("node_breakdowns") or {}
    w_res = m.get("resource_weight", 0.70)
    w_mob = m.get("mobility_weight", 0.30)
    req = m.get("workload_requests", {})

    if decision.policy_name == "gpu-hpa":
        print(_box_line("CLUSTER HARDWARE TELEMETRY & GPU UTILIZATION (HPA Target: 80%)"))
    elif decision.policy_name == "pure-ratio-reactive":
        print(_box_line("CLUSTER HARDWARE TELEMETRY & VRAM ALLOCATION (Pure Ratio)"))
    elif decision.policy_name == "concurrency-only":
        print(_box_line("CLUSTER HARDWARE TELEMETRY & CONCURRENCY ALLOCATION"))
    elif decision.policy_name.startswith("static"):
        print(_box_line("CLUSTER HARDWARE TELEMETRY & STATIC REPLICA ALLOCATION"))
    else:
        print(_box_line("CLUSTER HARDWARE TELEMETRY & BASELINE HEADROOM (Anti Flip-Flop Active)"))

    if req:
        demand_str = (
            f"Workload Demand R(p): CPU={req.get('cpu', 0.0):.1f}c | RAM={req.get('ram', 0.0):.1f}GB | "
            f"GPU={req.get('gpu', 0.0):.0f}c | VRAM={req.get('vram', 0.0):.1f}GB"
        )
        print(_box_line(demand_str))

    if node_breakdowns:
        w_t1 = [17, 26, 26, 22]
        print(_format_divider(w_t1, left="├", mid="┬", right="┤"))
        print(_format_row(["Node", "Telemetry (Used / Cap)", "Empty Baseline (Bg)", "Headroom (h_k)"], w_t1))
        print(_format_divider(w_t1))

        sorted_nodes = sorted(
            node_breakdowns.items(),
            key=lambda item: item[1].get("total_score", 0.0),
            reverse=True,
        )

        for idx, (name, d) in enumerate(sorted_nodes):
            is_host = d.get("is_current_host", False)
            node_tag = f"{name} [HOST]" if is_host else name
            cap = d.get("capacity", {})
            u_tel = d.get("telemetry_used", {})
            h_dim = d.get("dimension_headroom", {})

            # Compute empty baseline by discounting vLLM if host
            r_c = req.get("cpu", 0.0) if is_host else 0.0
            r_m = req.get("ram", 0.0) if is_host else 0.0
            r_g = req.get("gpu", 0.0) if is_host else 0.0
            r_v = req.get("vram", 0.0) if is_host else 0.0

            u_base_c = max(0.0, u_tel.get("cpu", 0.0) - r_c)
            u_base_m = max(0.0, u_tel.get("ram", 0.0) - r_m)
            u_base_g = max(0.0, u_tel.get("gpu", 0.0) - r_g)
            u_base_v = max(0.0, u_tel.get("vram", 0.0) - r_v)

            pct_c = int((u_tel.get('cpu', 0) / max(1.0, cap.get('cpu', 1))) * 100)
            tel_c = f"CPU : {u_tel.get('cpu', 0):.1f}/{cap.get('cpu', 0):.1f}c ({pct_c}%)"
            base_c = f"CPU : {u_base_c:.1f}/{cap.get('cpu', 0):.1f}c"
            head_c = f"CPU : {h_dim.get('cpu', 0):.2f}"
            print(_format_row([node_tag, tel_c, base_c, head_c], w_t1))

            pct_m = int((u_tel.get('ram', 0) / max(1.0, cap.get('ram', 1))) * 100)
            tel_m = f"RAM : {u_tel.get('ram', 0):.1f}/{cap.get('ram', 0):.1f}G ({pct_m}%)"
            base_m = f"RAM : {u_base_m:.1f}/{cap.get('ram', 0):.1f}G"
            head_m = f"RAM : {h_dim.get('ram', 0):.2f}"
            print(_format_row(["", tel_m, base_m, head_m], w_t1))

            pct_g = int((u_tel.get('gpu', 0) / max(1.0, cap.get('gpu', 1))) * 100)
            tel_g = f"GPU : {u_tel.get('gpu', 0):.0f}/{cap.get('gpu', 0):.0f}c ({pct_g}%)"
            base_g = f"GPU : {u_base_g:.0f}/{cap.get('gpu', 0):.0f}c"
            head_g = f"GPU : {h_dim.get('gpu', 0):.2f}"
            print(_format_row(["", tel_g, base_g, head_g], w_t1))

            pct_v = int((u_tel.get('vram', 0) / max(1.0, cap.get('vram', 1))) * 100)
            tel_v = f"VRAM: {u_tel.get('vram', 0):.1f}/{cap.get('vram', 0):.1f}G ({pct_v}%)"
            base_v = f"VRAM: {u_base_v:.1f}/{cap.get('vram', 0):.1f}G"
            head_v = f"VRAM: {h_dim.get('vram', 0):.2f}"
            print(_format_row(["", tel_v, base_v, head_v], w_t1))

            if idx < len(sorted_nodes) - 1:
                print(_format_divider(w_t1))

        print(div_b)

        # 3. Candidate Breakdown Table
        if decision.policy_name == "gpu-hpa":
            tgt_gpu = m.get("target_gpu_util_pct", 80.0)
            print(_box_line(f"CANDIDATE GPU ALLOCATION & UTILIZATION (Target={tgt_gpu:.0f}%, Default K8s Scheduler)"))
            w_t2 = [14, 7, 14, 14, 13, 13, 13]
            print(_format_divider(w_t2, left="├", mid="┬", right="┤"))
            print(_format_row(["Node", "Role", "GPU Util (%)", "VRAM Used", "VRAM Avail", "GPU Ready", "Outcome"], w_t2))
            print(_format_divider(w_t2))

            for name, d in sorted_nodes:
                is_winner = name in decision.target_nodes
                is_host = d.get("is_current_host", False)
                role = "HOST" if is_host else "PEER"
                outcome = "★ WINNER" if is_winner else "CANDIDATE"

                cap = d.get("capacity", {})
                u_tel = d.get("telemetry_used", {})
                g_util = d.get("gpu_util_pct", 0.0)
                v_used = u_tel.get("vram", 0.0)
                v_tot = cap.get("vram", 0.0)
                v_avail = max(0.0, v_tot - v_used)
                has_gpu = "YES" if cap.get("gpu", 0) > 0 else "NO GPU"

                g_str = f"{g_util:.1f}%"
                vu_str = f"{v_used:.1f}GB"
                va_str = f"{v_avail:.1f}GB"

                print(_format_row([name, role, g_str, vu_str, va_str, has_gpu, outcome], w_t2))

            print(div_b)

        elif decision.policy_name == "pure-ratio-reactive" or decision.policy_name.startswith("static"):
            print(_box_line("CANDIDATE VRAM ALLOCATION RANKING (Ranked by Available VRAM)"))
            w_t2 = [14, 7, 14, 14, 13, 13, 13]
            print(_format_divider(w_t2, left="├", mid="┬", right="┤"))
            print(_format_row(["Node", "Role", "VRAM Avail", "VRAM Used", "GPU Util", "VRAM Total", "Outcome"], w_t2))
            print(_format_divider(w_t2))

            for name, d in sorted_nodes:
                is_winner = name in decision.target_nodes
                is_host = d.get("is_current_host", False)
                role = "HOST" if is_host else "PEER"
                outcome = "★ WINNER" if is_winner else "CANDIDATE"

                cap = d.get("capacity", {})
                u_tel = d.get("telemetry_used", {})
                v_used = u_tel.get("vram", 0.0)
                v_tot = cap.get("vram", 0.0)
                v_avail = max(0.0, v_tot - v_used)
                g_util = (u_tel.get("gpu", 0.0) / max(1.0, cap.get("gpu", 1.0))) * 100.0

                va_str = f"{v_avail:.1f}GB"
                vu_str = f"{v_used:.1f}GB"
                gu_str = f"{g_util:.1f}%"
                vt_str = f"{v_tot:.1f}GB"

                print(_format_row([name, role, va_str, vu_str, gu_str, vt_str, outcome], w_t2))

            print(div_b)

        else:
            # Adaptive guarded policy
            print(_box_line(f"CANDIDATE FITNESS SCORING BREAKDOWN (W_res={w_res:.2f}, W_mob={w_mob:.2f}, Sticky_affinity=+0.15)"))
            w_t2 = [14, 7, 14, 14, 13, 13, 13]
            print(_format_divider(w_t2, left="├", mid="┬", right="┤"))
            print(_format_row(["Node", "Role", "Resource (R)", "Mobility (M)", "Sticky Aff.", "Final Score", "Outcome"], w_t2))
            print(_format_divider(w_t2))

            for name, d in sorted_nodes:
                is_winner = name in decision.target_nodes
                is_evicted = name in decision.deschedule_nodes
                is_host = d.get("is_current_host", False)

                role = "HOST" if is_host else "PEER"
                outcome = "★ WINNER" if is_winner else ("EVICTED" if is_evicted else "CANDIDATE")

                r_val = d.get("resource_score", 0.0)
                m_val = d.get("mobility_score", 0.0)
                aff = d.get("affinity_bonus", 0.0)
                tot = d.get("total_score", 0.0)

                r_str = f"{r_val:.2f} ({w_res * r_val:.3f})"
                m_str = f"{m_val:.2f} ({w_mob * m_val:.3f})"
                aff_str = f"+{aff:.3f}" if aff > 0 else "+0.000"
                score_str = f"{tot:.3f}"

                print(_format_row([name, role, r_str, m_str, aff_str, score_str, outcome], w_t2))

            print(div_b)

    # 4. Decision & Kubernetes Actuation
    print(_box_line("DECISION & KUBERNETES ACTUATION:"))
    scale_summary = f"  • Scaling Action   : {decision.scale_reason} (Direction: {decision.scale_direction}, Target Replicas: {decision.target_replicas})"
    print(_box_line(scale_summary))
    target_summary = f"  • Placement Target : {decision.target_nodes} ({decision.placement_reason})"
    print(_box_line(target_summary))
    if is_pending_actuation:
        act_summary = f"  • Actuation Status : ⏳ Initiating Kubernetes mutation / LMCache KV migration to {decision.target_nodes}..."
    elif actuation is not None:
        status_sym = "✓" if actuation.success else "✗"
        act_summary = f"  • Actuation Result : {status_sym} {actuation.message}"
    else:
        act_summary = "  • Actuation Result : ✓ No mutation needed (current deployment state matches optimal target)"
    print(_box_line(act_summary))
    print(bot_b + "\n")


def print_actuation_outcome(actuation: ActuationResult) -> None:
    """Render a structured terminal card showing the outcome of Kubernetes actuation."""
    W = 94
    top_b = "┌" + ("─" * W) + "┐"
    div_b = "├" + ("─" * W) + "┤"
    bot_b = "└" + ("─" * W) + "┘"
    status_sym = "✓ SUCCESS" if actuation.success else "✗ FAILED"
    title = f"KUBERNETES ACTUATION EXECUTION OUTCOME  •  [{status_sym}]"
    print("\n" + top_b)
    print(_box_line(f"{title:^{W-2}}"))
    print(div_b)
    target_info = (
        f"  • Workload / Target : {actuation.namespace}/{actuation.workload_name} -> "
        f"'{actuation.target_node}' (Mechanism: {actuation.mechanism})"
    )
    print(_box_line(target_info))
    print(_box_line(f"  • Execution Details : {actuation.message}"))
    print(bot_b + "\n")


def print_decision_summary(
    result: PlacementResult,
    actuation: ActuationResult | None = None,
) -> None:
    """Render a structured tabular report of filtering, scoring, and actuation."""
    print("\n" + "=" * 92)
    print(
        f"PLACEMENT DECISION REPORT | Workload: {result.workload.namespace}/{result.workload.name}"
    )
    req = result.workload.requests
    print(
        f"Requested Demand R(p)     | CPU={req.cpu:.1f} cores, RAM={req.ram:.1f} GB, "
        f"GPU={req.gpu:.0f} cores, VRAM={req.vram:.1f} GB"
    )
    print("=" * 92)

    if result.rejected_nodes:
        print("\n[Stage 1: Filtered-Out Nodes (Hard Constraints)]")
        for node_name, reason in result.rejected_nodes.items():
            print(f"  ✗ {node_name:<22} -> {reason}")

    print("\n[Stage 2: Feasible Nodes N_f & Fitness Scores F(n, p) = w_res*S_res + w_loc*S_loc]")
    if not result.feasible_evaluations:
        print("  (none — N_f is empty)")
    else:
        header = (
            f"  {'Rank':<5} | {'Node':<20} | {'Tier':<8} | {'F(n, p)':<8} | "
            f"{'S_res':<7} | {'S_loc':<7} | {'CPU Avail':<9} | {'RAM Avail':<9} | {'GPU Avail':<9} | {'VRAM Avail':<10}"
        )
        print(header)
        print("  " + "-" * 105)
        for idx, ev in enumerate(result.feasible_evaluations, start=1):
            n = ev.node
            av = n.available
            marker = "*" if result.selected_node and n.name == result.selected_node.name else " "
            s_res = ev.scorer_breakdown.get("resource-headroom-scorer", 0.0)
            s_loc = ev.scorer_breakdown.get("traffic-locality-scorer", 0.0)
            print(
                f" {marker}#{idx:<4} | {n.name:<20} | {n.tier:<8} | {ev.total_score:<8.4f} | "
                f"{s_res:<7.4f} | {s_loc:<7.4f} | {av.cpu:>5.1f}c   | {av.ram:>5.1f}GB  | "
                f"{av.gpu:>6.0f}c  | {av.vram:>5.1f}GB"
            )

    print("\n[Stage 3: Optimal Selection & Actuation]")
    print(f"  • Feasible     : {result.feasible}")
    print(
        f"  • Winner (n*)  : {result.selected_node.name if result.selected_node else 'None'}"
    )
    if result.selected_score is not None:
        print(f"  • Score F(n*,p): {result.selected_score:.4f}")
    print(f"  • Decision     : {result.reason}")
    if actuation is not None:
        print(f"  • K8s Actuation: {actuation.message}")
    print("=" * 92 + "\n")


def parse_args() -> argparse.Namespace:
    default_k8s = KubernetesSettings()
    default_lmcache = LMCacheSettings()
    parser = argparse.ArgumentParser(
        description="5G Two-Tier MEC Custom Placement & Scaling Controller"
    )
    parser.add_argument(
        "--policy",
        choices=["adaptive", "pure_ratio", "concurrency", "static_1", "static_2", "pipeline_only", "gpu_hpa"],
        default="adaptive",
        help="Scaling & placement policy strategy (default: 'adaptive' per Section 5)",
    )
    parser.add_argument(
        "--concurrency-n-safe", type=float, default=None,
        help="Required for concurrency policy: independently calibrated safe outstanding requests per Ready replica",
    )
    parser.add_argument(
        "--concurrency-max-sample-age", type=float, default=30.0,
        help="Maximum vLLM demand scrape age in seconds (default: 30)",
    )
    parser.add_argument(
        "--gpu-target-util",
        type=float,
        default=80.0,
        help="Target GPU compute utilization for GPU-HPA policy (default: 80.0%%)",
    )
    parser.add_argument(
        "--slo-ms",
        type=float,
        default=3000.0,
        help="Target P90 latency SLO in milliseconds (default: 3000.0 ms = 3.0s)",
    )
    parser.add_argument(
        "--startup-lag",
        type=float,
        default=120.0,
        help="Replica startup lag T_startup in seconds (default: 120.0s)",
    )
    parser.add_argument(
        "--cooldown-down",
        type=float,
        default=180.0,
        help="Scale-down stabilization cooldown window in seconds (default: 180.0s)",
    )
    parser.add_argument(
        "--max-replicas",
        type=int,
        default=3,
        help="Maximum edge replicas allowed across GPU nodes (default: 3)",
    )
    parser.add_argument(
        "--prom-url",
        default=os.getenv("PROM_URL", "http://10.34.211.140:30990"),
        help="Prometheus HTTP endpoint URL",
    )
    parser.add_argument(
        "--deployment",
        default="vllm-edge-inference",
        help="Target Kubernetes Deployment or Pod name",
    )
    parser.add_argument(
        "--namespace",
        default="services",
        help="Target Kubernetes namespace",
    )
    parser.add_argument(
        "--manifest",
        default=default_k8s.manifest_path,
        help="Path to Deployment YAML manifest used to bootstrap on cold start",
    )
    parser.add_argument(
        "--replicas",
        type=int,
        default=1,
        help="Initial replica count when bootstrapping Deployment from cold start",
    )
    parser.add_argument(
        "--req-cpu",
        type=float,
        default=2.0,
        help="Requested CPU cores R_cpu(p)",
    )
    parser.add_argument(
        "--req-ram",
        type=float,
        default=4.0,
        help="Requested RAM in GB R_ram(p)",
    )
    parser.add_argument(
        "--req-gpu",
        type=float,
        default=0.0,
        help="Requested GPU CUDA cores R_gpu(p) (default: 0.0)",
    )
    parser.add_argument(
        "--req-vram",
        type=float,
        default=6.0,
        help="Requested GPU VRAM in GB R_vram(p)",
    )
    parser.add_argument(
        "--theta-crit",
        type=float,
        default=0.80,
        help="Node CPU/GPU critical saturation threshold (default: 0.80)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate Kubernetes API mutations without modifying live cluster state",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        default=True,
        help="Run a single evaluation cycle and exit (default: True)",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Run continuously in a closed loop every --poll-interval seconds",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=10.0,
        help="Polling interval in seconds when --loop is enabled",
    )
    parser.add_argument(
        "--resource-weight",
        type=float,
        default=0.70,
        help="Pipeline weight for ResourceHeadroomScorer (default: 0.70)",
    )
    parser.add_argument(
        "--locality-weight",
        type=float,
        default=0.30,
        help="Pipeline weight for TrafficLocalityScorer (default: 0.30)",
    )
    parser.add_argument(
        "--associated-gnb",
        default=None,
        help="Explicit serving gNodeB association/affinity (e.g. 'gnb-3', 'gnb-2')",
    )
    parser.add_argument(
        "--deschedule",
        action="store_true",
        help="On-demand descheduler: identify and terminate the pod on the worst-scoring node immediately",
    )
    parser.add_argument(
        "--record-telemetry",
        action="store_true",
        default=True,
        help="Record cluster telemetry snapshots to test/results/telemetry_<timestamp>.jsonl (default: True)",
    )
    parser.add_argument(
        "--telemetry-file",
        default=None,
        help="Explicit output path for cluster telemetry JSONL log",
    )
    parser.add_argument(
        "--enable-lmcache",
        action="store_true",
        default=os.getenv("LMCACHE_ENABLED", "1").lower() not in ("0", "false", "no"),
        help="Enable proactive LMCache & Mooncake P2P KV-Cache migration during pod relocation (default: True)",
    )
    parser.add_argument(
        "--disable-lmcache",
        action="store_false",
        dest="enable_lmcache",
        help="Disable proactive LMCache KV-Cache migration during pod relocation",
    )
    parser.add_argument(
        "--lmcache-coordinator-url",
        default=os.getenv("LMCACHE_COORDINATOR_URL", "http://10.34.211.140:30930"),
        help="LMCache Coordinator URL (default: http://10.34.211.140:30930)",
    )
    parser.add_argument(
        "--lmcache-registry",
        default=default_lmcache.registry_path,
        help="Path to KV sessions JSON registry file (default: None)",
    )
    parser.add_argument(
        "--lmcache-verify-timeout",
        type=float,
        default=30.0,
        help="Timeout in seconds for LMCache prefetch and directory verification (default: 30.0)",
    )
    parser.add_argument(
        "--metric",
        choices=["rtt", "ttft"],
        default="rtt",
        help="Active SLO evaluation latency metric: 'rtt' (full response time) or 'ttft' (Time-to-First-Token) (default: 'rtt')",
    )
    parser.add_argument(
        "--use-ttft",
        action="store_true",
        help="Run controller in TTFT mode (convenience flag equivalent to --metric ttft)",
    )
    parser.add_argument(
        "--initial-mu-rps",
        type=float,
        default=3.8,
        help="Initial estimated service capacity in req/s per replica (default: 3.8 for RTX 4090)",
    )
    parser.add_argument(
        "--n-knee",
        type=float,
        default=7.0,
        help="Calibrated saturation knee concurrency per replica (default: 7.0)",
    )
    parser.add_argument(
        "--n-safe",
        type=float,
        default=6.0,
        help="Calibrated safe in-flight concurrency per replica before proactive scale-up (default: 6.0)",
    )
    parser.add_argument(
        "--scaling-only",
        action="store_true",
        help="For --policy adaptive, actuate only Deployment replica count; leave placement to Kubernetes",
    )
    args = parser.parse_args()
    if args.policy == "concurrency" and args.concurrency_n_safe is None:
        parser.error("--policy concurrency requires a calibrated --concurrency-n-safe")
    if args.policy == "concurrency" and (args.deployment != "vllm-edge-inference" or args.namespace != "services"):
        parser.error("concurrency demand discovery currently supports only services/vllm-edge-inference")
    if args.scaling_only and args.policy != "adaptive":
        parser.error("--scaling-only requires --policy adaptive")
    if args.scaling_only and args.deschedule:
        parser.error("--scaling-only cannot be combined with --deschedule")
    return args


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    args = parse_args()
    metric_mode = "ttft" if args.use_ttft else args.metric
    logger.info("Operating SLO Latency Metric: %s (Target SLO: %.1fms)", metric_mode.upper(), args.slo_ms)

    enable_lmcache = args.enable_lmcache
    if args.policy == "gpu_hpa":
        if enable_lmcache:
            logger.info(
                "Disabling LMCache proactive KV migration for standard Kubernetes GPU-HPA baseline "
                "(native K8s HPA does not perform P2P KV cache migration)."
            )
        enable_lmcache = False

    settings = ControllerSettings(
        prometheus=PrometheusSettings(
            base_url=args.prom_url,
            fallback_to_mock_on_error=True,
        ),
        weights=ResourceWeights(
            vram=0.40,
            gpu=0.30,
            cpu=0.15,
            ram=0.15,
        ),
        thresholds=SaturationThresholds(
            cpu_crit=args.theta_crit,
            gpu_crit=args.theta_crit,
        ),
        kubernetes=KubernetesSettings(
            default_namespace=args.namespace,
            default_replicas=args.replicas,
            manifest_path=args.manifest,
            dry_run=args.dry_run,
        ),
        lmcache=LMCacheSettings(
            enabled=enable_lmcache,
            coordinator_url=args.lmcache_coordinator_url,
            registry_path=args.lmcache_registry,
            verify_timeout=args.lmcache_verify_timeout,
        ),
        poll_interval_seconds=args.poll_interval,
        metric_mode=metric_mode,
        resource_scorer_weight=args.resource_weight,
        locality_scorer_weight=args.locality_weight,
    )

    workload = Workload(
        name=args.deployment,
        namespace=args.namespace,
        requests=ResourceVector(
            cpu=args.req_cpu,
            ram=args.req_ram,
            gpu=args.req_gpu,
            vram=args.req_vram,
        ),
        associated_gnb_id=args.associated_gnb,
    )

    # Initialize requested policy strategy
    policy: BasePolicy | None = None
    if args.policy == "adaptive":
        policy = AdaptiveGuardedPolicy(
            slo_target_ms=args.slo_ms,
            startup_lag_sec=args.startup_lag,
            cooldown_down_sec=args.cooldown_down,
            min_replicas=1,
            max_replicas=args.max_replicas,
            initial_mu_rps=args.initial_mu_rps,
            resource_weight=args.resource_weight,
            mobility_weight=args.locality_weight,
            n_knee_per_replica=args.n_knee,
            n_safe_per_replica=args.n_safe,
        )
    elif args.policy == "pure_ratio":
        policy = PureRatioPolicy(
            slo_target_ms=args.slo_ms,
            min_replicas=1,
            max_replicas=args.max_replicas,
        )
    elif args.policy == "concurrency":
        policy = ConcurrencyPolicy(
            n_safe_per_replica=args.concurrency_n_safe,
            min_replicas=1,
            max_replicas=args.max_replicas,
            cooldown_down_sec=args.cooldown_down,
            max_sample_age_sec=args.concurrency_max_sample_age,
        )
    elif args.policy == "static_1":
        policy = StaticPolicy(target_replicas=1)
    elif args.policy == "static_2":
        policy = StaticPolicy(target_replicas=2)
    elif args.policy == "gpu_hpa":
        policy = GPUHpaPolicy(
            target_gpu_util_pct=args.gpu_target_util,
            tolerance=0.10,
            slo_target_ms=args.slo_ms,
            min_replicas=1,
            max_replicas=args.max_replicas,
            cooldown_down_sec=args.cooldown_down,
        )
    elif args.policy == "pipeline_only":
        policy = None

    controller = build_default_controller(
        settings=settings,
        policy=policy,
        metric_mode=metric_mode,
        scaling_only=args.scaling_only,
    )

    if args.deschedule:
        logger.info("Executing on-demand descheduler run...")
        actuation = controller.deschedule_worst(workload=workload)
        status_sym = "✓" if actuation.success else "✗"
        print("\n" + "=" * 92)
        print(f"ON-DEMAND DESCHEDULER REPORT | Workload: {workload.namespace}/{workload.name}")
        print("=" * 92)
        print(f"  • Descheduler Result {status_sym}: {actuation.message}")
        print("=" * 92 + "\n")
        return

    telemetry_file = args.telemetry_file
    if telemetry_file is None and args.record_telemetry:
        from pathlib import Path
        import time
        repo_root = Path(__file__).resolve().parent.parent
        results_dir = repo_root / "test" / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        telemetry_file = str(results_dir / f"telemetry_{int(time.time())}.jsonl")

    max_iters = None if args.loop else 1
    controller.run_loop(
        workload=workload,
        max_iterations=max_iters,
        telemetry_file=telemetry_file,
    )


if __name__ == "__main__":
    main()
