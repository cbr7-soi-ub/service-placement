#!/usr/bin/env python3
"""Entry point for the Two-Tier 5G MEC Custom Placement Controller."""

from __future__ import annotations

import argparse
import logging
import time

from config.settings import (
    ControllerSettings,
    KubernetesSettings,
    PrometheusSettings,
    ResourceWeights,
    SaturationThresholds,
)
from engine.filters.capacity_filter import CapacityFilter
from engine.filters.latency_filter import LatencyFilter
from engine.models import Node, PlacementResult, ResourceVector, Workload
from engine.pipeline import DecisionPipeline, TargetSelector
from engine.scorers.resource_headroom_scorer import ResourceHeadroomScorer
from engine.scorers.traffic_locality_scorer import TrafficLocalityScorer
from orchestrator.k8s_client import ActuationResult, KubernetesPlacementClient
from telemetry.base import MetricCollector
from telemetry.mobility_collector import MobilityCollector, MobilityMetricsSnapshot
from telemetry.prometheus_collector import PrometheusNodeCollector
from telemetry.slo_collector import SLOCollector, SLOMetricsSnapshot

logger = logging.getLogger("mec-placement-controller")


class MECPlacementController:
    """Closed-loop placement controller wiring Collectors -> DecisionPipeline -> K8sActuator."""

    def __init__(
        self,
        settings: ControllerSettings,
        node_collector: MetricCollector[list[Node]],
        pipeline: DecisionPipeline,
        k8s_client: KubernetesPlacementClient,
        slo_collector: MetricCollector[SLOMetricsSnapshot] | None = None,
        mobility_collector: MetricCollector[MobilityMetricsSnapshot] | None = None,
    ) -> None:
        self._settings = settings
        self._node_collector = node_collector
        self._pipeline = pipeline
        self._k8s_client = k8s_client
        self._slo_collector = slo_collector or SLOCollector()
        self._mobility_collector = mobility_collector or MobilityCollector()

    def reconcile_once(
        self, workload: Workload
    ) -> tuple[PlacementResult, ActuationResult | None]:
        """Run one closed-loop placement evaluation and actuate if required."""
        # 1. Collect infrastructure telemetry (and stubbed SLO/Mobility snapshots)
        nodes = self._node_collector.collect()
        slo_snapshot = self._slo_collector.collect()
        mobility_snapshot = self._mobility_collector.collect()

        # 2. Execute Stage 1 (Filtering) -> Stage 2 (Scoring) -> Optimal Selection
        decision = self._pipeline.evaluate(
            nodes=nodes,
            workload=workload,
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
            return decision, None

        if not decision.rescheduled:
            logger.info(
                "No placement mutation needed for '%s/%s': %s",
                workload.namespace,
                workload.name,
                decision.reason,
            )
            return decision, None

        # 3. Actuate placement in Kubernetes
        actuation = self._k8s_client.place_workload(
            workload=workload,
            target_node=decision.selected_node.name,
        )
        return decision, actuation

    def run_loop(
        self,
        workload: Workload,
        max_iterations: int | None = None,
    ) -> None:
        """Run the continuous closed-loop automation cycle (supporting cold-start bootstrap)."""
        iteration = 0
        # Sync initial placement from K3s if not explicitly provided (None -> Cold Start)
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
        if detected_node is None:
            logger.info(
                "Cold-start detected: '%s/%s' has no active instance deployed.",
                current_workload.namespace,
                current_workload.name,
            )
        else:
            logger.info(
                "Detected existing placement for '%s/%s' on node '%s'.",
                current_workload.namespace,
                current_workload.name,
                detected_node,
            )

        while max_iterations is None or iteration < max_iterations:
            iteration += 1
            logger.info("=== Control Loop Iteration #%d ===", iteration)
            decision, actuation = self.reconcile_once(current_workload)
            print_decision_summary(decision, actuation)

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
                    max_latency_ms=current_workload.max_latency_ms,
                    associated_gnb_id=current_workload.associated_gnb_id,
                    kv_session_id=current_workload.kv_session_id,
                )

            if max_iterations is not None and iteration >= max_iterations:
                break
            time.sleep(self._settings.poll_interval_seconds)


def build_default_controller(
    settings: ControllerSettings | None = None,
    mock_nodes: list[Node] | None = None,
) -> MECPlacementController:
    """Factory wiring all modular components via dependency injection."""
    cfg = settings or ControllerSettings()

    # 1. Telemetry Collectors
    node_collector = PrometheusNodeCollector(
        settings=cfg.prometheus,
        mock_nodes=mock_nodes,
    )
    slo_collector = SLOCollector()
    mobility_collector = MobilityCollector()

    # 2. Stage 1 Filters & Stage 2 Scorers
    capacity_filter = CapacityFilter(thresholds=cfg.thresholds)
    latency_filter = LatencyFilter(enabled=False)  # Stub for future propagation bounds

    resource_scorer = ResourceHeadroomScorer(weights=cfg.weights)
    locality_scorer = TrafficLocalityScorer()  # Stub for future UE mobility scoring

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

    # 3. Kubernetes API Actuator
    k8s_client = KubernetesPlacementClient(settings=cfg.kubernetes)

    return MECPlacementController(
        settings=cfg,
        node_collector=node_collector,
        pipeline=pipeline,
        k8s_client=k8s_client,
        slo_collector=slo_collector,
        mobility_collector=mobility_collector,
    )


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

    print("\n[Stage 2: Feasible Nodes N_f & Fitness Scores F(n, p) = S_res(n, p)]")
    if not result.feasible_evaluations:
        print("  (none — N_f is empty)")
    else:
        header = (
            f"  {'Rank':<5} | {'Node':<22} | {'Tier':<8} | {'F(n, p)':<9} | "
            f"{'CPU Avail':<10} | {'RAM Avail':<10} | {'GPU Avail':<11} | {'VRAM Avail':<10}"
        )
        print(header)
        print("  " + "-" * 88)
        for idx, ev in enumerate(result.feasible_evaluations, start=1):
            n = ev.node
            av = n.available
            marker = "*" if result.selected_node and n.name == result.selected_node.name else " "
            print(
                f" {marker}#{idx:<4} | {n.name:<22} | {n.tier:<8} | {ev.total_score:<9.4f} | "
                f"{av.cpu:>5.1f}c    | {av.ram:>5.1f}GB   | {av.gpu:>6.0f}c    | {av.vram:>5.1f}GB"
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
    parser = argparse.ArgumentParser(
        description="5G Two-Tier MEC Custom Resource-Aware Placement Controller"
    )
    parser.add_argument(
        "--prom-url",
        default="http://10.34.100.93:30990",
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
        help="Path to Deployment YAML manifest used to bootstrap on cold start (when not yet deployed)",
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
        default=1000.0,
        help="Requested GPU CUDA cores R_gpu(p)",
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
        help="Run a single placement evaluation cycle and exit (default: True)",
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
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    args = parse_args()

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
        poll_interval_seconds=args.poll_interval,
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
    )

    controller = build_default_controller(settings=settings)
    max_iters = None if args.loop else 1
    controller.run_loop(workload=workload, max_iterations=max_iters)


if __name__ == "__main__":
    main()

