"""Unit tests for Stage 1 Filtering, Stage 2 Scoring, Pipeline, and K8s Actuation."""

from __future__ import annotations

import math
from unittest.mock import MagicMock
import unittest

from config.settings import (
    ControllerSettings,
    KubernetesSettings,
    ResourceWeights,
    SaturationThresholds,
)
from engine.filters.capacity_filter import CapacityFilter
from engine.filters.latency_filter import LatencyFilter
from engine.models import (
    ClusterState,
    Node,
    PlacementError,
    ResourceVector,
    Workload,
)
from engine.policies.base import PolicyDecision
from engine.pipeline import DecisionPipeline, TargetSelector
from engine.scorers.resource_headroom_scorer import ResourceHeadroomScorer
from engine.scorers.traffic_locality_scorer import TrafficLocalityScorer
from telemetry.mobility_collector import MobilityMetricsSnapshot
from telemetry.slo_collector import SLOMetricsSnapshot
from main import build_default_controller
from orchestrator.k8s_client import ActuationResult, KubernetesPlacementClient


def make_test_cluster_nodes() -> list[Node]:
    """Construct a realistic 4-node two-tier MEC cluster (RAN-MEC + CN-MEC):

    - `ran-mec-edge-1`: GPU node with plenty of free headroom (Expected Winner n*)
    - `ran-mec-gnb-2`:  GPU node with moderate load (Feasible, lower score)
    - `ran-mec-sat-3`:  GPU node with enough raw free capacity, but GPU utilization
                        is 85% >= theta_crit (0.80) -> Filtered out by saturation guardrail
    - `cn-mec-core-0`:  High-CPU/RAM core node, but no GPU (0 GPU, 0 VRAM)
                        -> Filtered out by resource feasibility when R_gpu > 0
    """
    return [
        Node(
            name="ran-mec-edge-1",
            tier="RAN-MEC",
            capacity=ResourceVector(cpu=16.0, ram=32.0, gpu=4608.0, vram=16.0),
            used=ResourceVector(cpu=4.0, ram=8.0, gpu=921.6, vram=2.0),  # 25% CPU, 20% GPU
            propagation_latency_ms=4.0,
            ue_arrival_rate_lambda=30.0,
        ),
        Node(
            name="ran-mec-gnb-2",
            tier="RAN-MEC",
            capacity=ResourceVector(cpu=16.0, ram=32.0, gpu=4608.0, vram=16.0),
            used=ResourceVector(cpu=8.0, ram=16.0, gpu=2304.0, vram=8.0),  # 50% CPU, 50% GPU
            propagation_latency_ms=2.5,
            ue_arrival_rate_lambda=70.0,
        ),
        Node(
            name="ran-mec-sat-3",
            tier="RAN-MEC",
            capacity=ResourceVector(cpu=16.0, ram=32.0, gpu=10000.0, vram=24.0),
            used=ResourceVector(cpu=4.0, ram=8.0, gpu=8500.0, vram=6.0),  # 85% GPU >= 0.80!
            propagation_latency_ms=3.0,
            ue_arrival_rate_lambda=10.0,
        ),
        Node(
            name="cn-mec-core-0",
            tier="CN-MEC",
            capacity=ResourceVector(cpu=32.0, ram=64.0, gpu=0.0, vram=0.0),
            used=ResourceVector(cpu=8.0, ram=16.0, gpu=0.0, vram=0.0),  # No GPU
            propagation_latency_ms=15.0,
            ue_arrival_rate_lambda=0.0,
        ),
    ]


class TestResourceAwarePlacement(unittest.TestCase):
    """Verifies Filtering, Resource Headroom Scoring S_res(n, p), and Pipeline modularity."""

    def setUp(self) -> None:
        self.nodes = make_test_cluster_nodes()
        self.workload = Workload(
            name="vllm-edge-inference",
            namespace="services",
            requests=ResourceVector(
                cpu=2.0,
                ram=4.0,
                gpu=1000.0,
                vram=6.0,
            ),
        )

    def test_stage1_filtering_feasibility_and_saturation_guardrails(self) -> None:
        """CapacityFilter must admit only nodes with C_avail >= R and U_CPU, U_GPU < 0.80."""
        cap_filter = CapacityFilter(thresholds=SaturationThresholds(cpu_crit=0.80, gpu_crit=0.80))
        feasible, rejected = cap_filter.filter_with_reasons(self.nodes, self.workload)

        feasible_names = [n.name for n in feasible]
        self.assertEqual(feasible_names, ["ran-mec-edge-1", "ran-mec-gnb-2"])

        # Verify exact rejection causes for the two filtered-out nodes
        self.assertIn("ran-mec-sat-3", rejected)
        self.assertIn("GPU saturation guardrail exceeded", rejected["ran-mec-sat-3"])

        self.assertIn("cn-mec-core-0", rejected)
        self.assertIn("Insufficient available capacity", rejected["cn-mec-core-0"])
        self.assertIn("GPU", rejected["cn-mec-core-0"])
        self.assertIn("VRAM", rejected["cn-mec-core-0"])

    def test_stage2_exact_resource_headroom_formula(self) -> None:
        """Verify S_res(n, p) matches the exact specification formula to 1e-9 precision."""
        cluster_state = ClusterState.from_nodes(self.nodes)

        # Cluster-wide max capacities across ALL 4 nodes:
        # C_cpu_max = 32.0 (from cn-mec-core-0)
        # C_ram_max = 64.0 (from cn-mec-core-0)
        # C_gpu_max = 10000.0 (from ran-mec-sat-3)
        # C_vram_max = 24.0 (from ran-mec-sat-3)
        self.assertEqual(cluster_state.max_capacity.cpu, 32.0)
        self.assertEqual(cluster_state.max_capacity.ram, 64.0)
        self.assertEqual(cluster_state.max_capacity.gpu, 10000.0)
        self.assertEqual(cluster_state.max_capacity.vram, 24.0)

        scorer = ResourceHeadroomScorer(
            weights=ResourceWeights(vram=0.40, gpu=0.30, cpu=0.15, ram=0.15)
        )

        # Manual calculation for node `ran-mec-edge-1`:
        # C = (16, 32, 4608, 16), U = (4, 8, 921.6, 2), R = (2, 4, 1000, 6)
        # Residual (C - U - R):
        #   CPU : (16 - 4 - 2) / 32.0         = 10.0 / 32.0    = 0.3125
        #   RAM : (32 - 8 - 4) / 64.0         = 20.0 / 64.0    = 0.3125
        #   GPU : (4608 - 921.6 - 1000) / 10000 = 2686.4 / 10000 = 0.26864
        #   VRAM: (16 - 2 - 6) / 24.0         = 8.0 / 24.0     = 0.3333333333333333
        expected_edge_1 = (
            0.15 * (10.0 / 32.0)
            + 0.15 * (20.0 / 64.0)
            + 0.30 * (2686.4 / 10000.0)
            + 0.40 * (8.0 / 24.0)
        )
        actual_edge_1 = scorer.score(self.nodes[0], self.workload, cluster_state)
        self.assertTrue(
            math.isclose(actual_edge_1, expected_edge_1, rel_tol=1e-9),
            f"Expected {expected_edge_1}, got {actual_edge_1}",
        )

        # Manual calculation for node `ran-mec-gnb-2`:
        # C = (16, 32, 4608, 16), U = (8, 16, 2304, 8), R = (2, 4, 1000, 6)
        # Residual (C - U - R):
        #   CPU : (16 - 8 - 2) / 32.0         = 6.0 / 32.0     = 0.1875
        #   RAM : (32 - 16 - 4) / 64.0        = 12.0 / 64.0    = 0.1875
        #   GPU : (4608 - 2304 - 1000) / 10000 = 1304.0 / 10000 = 0.1304
        #   VRAM: (16 - 8 - 6) / 24.0         = 2.0 / 24.0     = 0.08333333333333333
        expected_gnb_2 = (
            0.15 * (6.0 / 32.0)
            + 0.15 * (12.0 / 64.0)
            + 0.30 * (1304.0 / 10000.0)
            + 0.40 * (2.0 / 24.0)
        )
        actual_gnb_2 = scorer.score(self.nodes[1], self.workload, cluster_state)
        self.assertTrue(
            math.isclose(actual_gnb_2, expected_gnb_2, rel_tol=1e-9),
            f"Expected {expected_gnb_2}, got {actual_gnb_2}",
        )
        self.assertGreater(actual_edge_1, actual_gnb_2)

    def test_anti_flip_flop_scoring_when_hosting_vllm(self) -> None:
        """A node hosting vLLM has its available resources restored by demand, matching an identical empty node."""
        cap = ResourceVector(cpu=16.0, ram=32.0, gpu=4608.0, vram=16.0)
        req = ResourceVector(cpu=2.0, ram=4.0, gpu=1000.0, vram=6.0)
        workload = Workload(name="vllm", namespace="services", requests=req)

        # Node A is hosting vLLM (background 2c, 4G, 0g, 0v + vLLM 2c, 4G, 1000g, 6v = 4c, 8G, 1000g, 6v)
        node_a = Node(name="gnb-2", capacity=cap, used=ResourceVector(cpu=4.0, ram=8.0, gpu=1000.0, vram=6.0))
        # Node B is empty of vLLM (background only: 2c, 4G, 0g, 0v)
        node_b = Node(name="gnb-3", capacity=cap, used=ResourceVector(cpu=2.0, ram=4.0, gpu=0.0, vram=0.0))

        cluster_state = ClusterState.from_nodes([node_a, node_b])
        scorer = ResourceHeadroomScorer()

        # Score Node A with is_current_node=True (hosted vLLM discounted)
        score_a = scorer.score(node_a, workload, cluster_state, is_current_node=True)
        # Score Node B with is_current_node=False (empty node receiving projected vLLM)
        score_b = scorer.score(node_b, workload, cluster_state, is_current_node=False)

        # Both nodes have identical background load, so their freeness scores must be identical
        self.assertAlmostEqual(score_a, score_b, places=6)

    def test_pipeline_selects_optimal_node(self) -> None:
        """DecisionPipeline must filter out invalid nodes and pick n* = argmax F(n, p)."""
        pipeline = (
            DecisionPipeline()
            .register_filter(CapacityFilter())
            .register_scorer(ResourceHeadroomScorer(), weight=1.0)
        )

        result = pipeline.evaluate(self.nodes, self.workload)
        self.assertTrue(result.feasible)
        self.assertIsNotNone(result.selected_node)
        assert result.selected_node is not None
        self.assertEqual(result.selected_node.name, "ran-mec-edge-1")
        self.assertEqual(len(result.feasible_evaluations), 2)
        self.assertEqual(set(result.rejected_nodes.keys()), {"ran-mec-sat-3", "cn-mec-core-0"})

    def test_pipeline_graceful_failure_when_no_feasible_nodes(self) -> None:
        """When N_f is empty, pipeline returns feasible=False or raises PlacementError."""
        oversized_workload = Workload(
            name="giant-llm-70b",
            namespace="services",
            requests=ResourceVector(cpu=8.0, ram=16.0, gpu=4000.0, vram=80.0),
        )
        pipeline = (
            DecisionPipeline()
            .register_filter(CapacityFilter())
            .register_scorer(ResourceHeadroomScorer(), weight=1.0)
        )

        result = pipeline.evaluate(self.nodes, oversized_workload, raise_on_unfeasible=False)
        self.assertFalse(result.feasible)
        self.assertIsNone(result.selected_node)
        self.assertEqual(len(result.rejected_nodes), 4)

        with self.assertRaises(PlacementError):
            pipeline.evaluate(self.nodes, oversized_workload, raise_on_unfeasible=True)

    def test_pipeline_modularity_with_future_latency_and_locality_plugins(self) -> None:
        """Enabling LatencyFilter and TrafficLocalityScorer works without modifying DecisionPipeline."""
        strict_latency_workload = Workload(
            name="vllm-edge-inference",
            namespace="services",
            requests=ResourceVector(cpu=2.0, ram=4.0, gpu=1000.0, vram=6.0),
            max_latency_ms=3.0,  # Rejects ran-mec-edge-1 (4.0ms), admits ran-mec-gnb-2 (2.5ms)
        )
        pipeline = (
            DecisionPipeline()
            .register_filter(CapacityFilter())
            .register_filter(LatencyFilter(enabled=True))
            .register_scorer(ResourceHeadroomScorer(), weight=0.6)
            .register_scorer(TrafficLocalityScorer(), weight=0.4)
        )

        result = pipeline.evaluate(self.nodes, strict_latency_workload)
        self.assertTrue(result.feasible)
        assert result.selected_node is not None
        self.assertEqual(result.selected_node.name, "ran-mec-gnb-2")
        self.assertIn("ran-mec-edge-1", result.rejected_nodes)

    def test_hysteresis_prevents_unnecessary_rescheduling(self) -> None:
        """TargetSelector keeps current_node unless new node exceeds score by improvement factor."""
        # Make ran-mec-edge-1 only slightly better than ran-mec-gnb-2
        close_nodes = [
            Node(
                name="ran-mec-edge-1",
                tier="RAN-MEC",
                capacity=ResourceVector(cpu=16.0, ram=32.0, gpu=4608.0, vram=16.0),
                used=ResourceVector(cpu=4.0, ram=8.0, gpu=1000.0, vram=3.0),
            ),
            Node(
                name="ran-mec-gnb-2",
                tier="RAN-MEC",
                capacity=ResourceVector(cpu=16.0, ram=32.0, gpu=4608.0, vram=16.0),
                used=ResourceVector(cpu=5.0, ram=10.0, gpu=1200.0, vram=4.0),
            ),
        ]
        placed_workload = Workload(
            name="vllm-edge-inference",
            namespace="services",
            requests=ResourceVector(cpu=2.0, ram=4.0, gpu=1000.0, vram=6.0),
            current_node="ran-mec-gnb-2",
        )
        pipeline = (
            DecisionPipeline(
                target_selector=TargetSelector(reschedule_improvement_factor=1.5)
            )
            .register_filter(CapacityFilter())
            .register_scorer(ResourceHeadroomScorer(), weight=1.0)
        )

        result = pipeline.evaluate(close_nodes, placed_workload)
        self.assertTrue(result.feasible)
        self.assertFalse(result.rescheduled)
        assert result.selected_node is not None
        self.assertEqual(result.selected_node.name, "ran-mec-gnb-2")

    def test_scaling_only_controller_ignores_placement_decision(self) -> None:
        policy = MagicMock()
        policy.evaluate.return_value = PolicyDecision(
            policy_name="adaptive-guarded",
            target_replicas=2,
            current_replicas=1,
            pending_replicas=0,
            target_nodes=["ran-mec-edge-1"],
            scale_direction="UP",
            scale_reason="test scale-up",
            placement_reason="would relocate",
            latency_ratio=1.2,
            estimated_mu_rps=3.8,
            deschedule_nodes=["ran-mec-gnb-2"],
        )
        settings = ControllerSettings(
            kubernetes=KubernetesSettings(default_namespace="services", dry_run=True)
        )
        controller = build_default_controller(
            settings=settings,
            mock_nodes=self.nodes,
            policy=policy,
            scaling_only=True,
        )
        controller._slo_collector = MagicMock(collect=MagicMock(return_value=SLOMetricsSnapshot()))
        controller._mobility_collector = MagicMock(
            collect=MagicMock(return_value=MobilityMetricsSnapshot())
        )
        k8s_client = MagicMock()
        k8s_client.get_deployment_replica_status.return_value = (1, 0, 1)
        k8s_client.get_deployment_pod_nodes.return_value = ["ran-mec-gnb-2"]
        k8s_client.patch_replica_count.return_value = ActuationResult(
            success=True,
            workload_name=self.workload.name,
            namespace=self.workload.namespace,
            target_node="",
            mechanism="replica-only-scaling",
            dry_run=True,
            message="dry run",
        )
        controller._k8s_client = k8s_client

        _, actuation = controller.reconcile_once(self.workload)

        self.assertIsNotNone(actuation)
        k8s_client.patch_replica_count.assert_called_once_with(
            workload=self.workload,
            target_replicas=2,
        )
        k8s_client.actuate_policy_decision.assert_not_called()
        self.assertEqual(
            k8s_client.get_deployment_pod_nodes.return_value, ["ran-mec-gnb-2"]
        )

    def test_end_to_end_controller_and_k8s_client_actuation(self) -> None:
        """Verify MECPlacementController invokes KubernetesPlacementClient on placement."""
        mock_apps_v1 = MagicMock()
        mock_core_v1 = MagicMock()
        mock_apps_v1.read_namespaced_deployment.return_value.spec.replicas = 1

        settings = ControllerSettings(
            kubernetes=KubernetesSettings(
                default_namespace="services",
                dry_run=False,
            )
        )
        controller = build_default_controller(
            settings=settings,
            mock_nodes=self.nodes,
        )
        # Inject mocked official Kubernetes API clients
        controller._k8s_client = KubernetesPlacementClient(
            settings=settings.kubernetes,
            apps_v1=mock_apps_v1,
            core_v1=mock_core_v1,
        )

        decision, actuation = controller.reconcile_once(self.workload)
        self.assertTrue(decision.feasible)
        self.assertIsNotNone(actuation)
        assert actuation is not None
        self.assertTrue(actuation.success)
        self.assertEqual(actuation.target_node, "ran-mec-edge-1")

        mock_apps_v1.patch_namespaced_deployment.assert_called_once_with(
            name="vllm-edge-inference",
            namespace="services",
            body={
                "spec": {
                    "template": {
                        "spec": {
                            "nodeSelector": {
                                "kubernetes.io/hostname": "ran-mec-edge-1",
                            }
                        }
                    }
                }
            },
        )

    def test_cold_start_bootstraps_deployment_from_manifest_on_404(self) -> None:
        """When no Deployment exists in K3s (404), cold start creates it from manifest onto n*."""
        from kubernetes.client.rest import ApiException

        mock_apps_v1 = MagicMock()
        mock_core_v1 = MagicMock()
        mock_apps_v1.read_namespaced_deployment.side_effect = ApiException(
            status=404, reason="Not Found"
        )

        settings = ControllerSettings(
            kubernetes=KubernetesSettings(
                default_namespace="services",
                default_replicas=1,
                dry_run=False,
            )
        )
        controller = build_default_controller(
            settings=settings,
            mock_nodes=self.nodes,
        )
        controller._k8s_client = KubernetesPlacementClient(
            settings=settings.kubernetes,
            apps_v1=mock_apps_v1,
            core_v1=mock_core_v1,
        )

        decision, actuation = controller.reconcile_once(self.workload)
        self.assertTrue(decision.feasible)
        assert actuation is not None
        self.assertTrue(actuation.success)
        self.assertEqual(actuation.mechanism, "cold-start-manifest-create")
        self.assertEqual(actuation.target_node, "ran-mec-edge-1")

        mock_apps_v1.create_namespaced_deployment.assert_called_once()
        created_body = mock_apps_v1.create_namespaced_deployment.call_args.kwargs["body"]
        self.assertEqual(created_body["spec"]["replicas"], 1)
        self.assertEqual(
            created_body["spec"]["template"]["spec"]["nodeSelector"]["kubernetes.io/hostname"],
            "ran-mec-edge-1",
        )

    def test_replica_only_patch_changes_only_spec_replicas(self) -> None:
        mock_apps_v1 = MagicMock()
        mock_core_v1 = MagicMock()
        k8s = KubernetesPlacementClient(
            settings=KubernetesSettings(default_namespace="services", dry_run=False),
            apps_v1=mock_apps_v1,
            core_v1=mock_core_v1,
        )

        result = k8s.patch_replica_count(self.workload, target_replicas=2)

        self.assertTrue(result.success)
        self.assertEqual(result.mechanism, "replica-only-scaling")
        mock_apps_v1.patch_namespaced_deployment.assert_called_once_with(
            name="vllm-edge-inference",
            namespace="services",
            body={"spec": {"replicas": 2}},
        )
        mock_apps_v1.read_namespaced_deployment.assert_not_called()
        mock_core_v1.delete_namespaced_pod.assert_not_called()


    def test_deschedule_worst_pod_annotates_and_deletes_pod(self) -> None:
        """deschedule_worst_pod must annotate lowest-cost deletion annotation and delete pod on worst node."""
        mock_apps_v1 = MagicMock()
        mock_core_v1 = MagicMock()

        pod_gnb2 = MagicMock()
        pod_gnb2.metadata.name = "vllm-pod-gnb2"
        pod_gnb2.metadata.deletion_timestamp = None
        pod_gnb2.spec.node_name = "ran-mec-gnb-2"

        pod_edge1 = MagicMock()
        pod_edge1.metadata.name = "vllm-pod-edge1"
        pod_edge1.metadata.deletion_timestamp = None
        pod_edge1.spec.node_name = "ran-mec-edge-1"

        mock_core_v1.list_namespaced_pod.return_value.items = [pod_gnb2, pod_edge1]

        settings = KubernetesSettings(default_namespace="services", dry_run=False)
        client = KubernetesPlacementClient(
            settings=settings,
            apps_v1=mock_apps_v1,
            core_v1=mock_core_v1,
        )
        client._connected = True

        result = client.deschedule_worst_pod(
            deployment_name="vllm-edge-inference",
            namespace="services",
            node_scores={"ran-mec-edge-1": 0.85, "ran-mec-gnb-2": 0.45},
            target_nodes=["ran-mec-edge-1"],
            deschedule_nodes=["ran-mec-gnb-2"],
        )

        self.assertTrue(result.success)
        self.assertEqual(result.target_node, "ran-mec-gnb-2")
        self.assertEqual(result.mechanism, "descheduler-pod-eviction")

        # Must annotate pod-deletion-cost: "-1000"
        mock_core_v1.patch_namespaced_pod.assert_called_once_with(
            name="vllm-pod-gnb2",
            namespace="services",
            body={"metadata": {"annotations": {"controller.kubernetes.io/pod-deletion-cost": "-1000"}}},
        )
        # Must issue delete request
        mock_core_v1.delete_namespaced_pod.assert_called_once_with(
            name="vllm-pod-gnb2",
            namespace="services",
        )

    def test_actuate_policy_decision_scale_down_triggers_descheduler(self) -> None:
        """When scale_direction is DOWN, actuate_policy_decision deschedules worst pod and scales down."""
        mock_apps_v1 = MagicMock()
        mock_core_v1 = MagicMock()

        current_dep = MagicMock()
        current_dep.spec.replicas = 2
        mock_apps_v1.read_namespaced_deployment.return_value = current_dep

        pod_gnb2 = MagicMock()
        pod_gnb2.metadata.name = "vllm-pod-gnb2"
        pod_gnb2.metadata.deletion_timestamp = None
        pod_gnb2.spec.node_name = "ran-mec-gnb-2"

        pod_edge1 = MagicMock()
        pod_edge1.metadata.name = "vllm-pod-edge1"
        pod_edge1.metadata.deletion_timestamp = None
        pod_edge1.spec.node_name = "ran-mec-edge-1"

        mock_core_v1.list_namespaced_pod.return_value.items = [pod_gnb2, pod_edge1]

        settings = KubernetesSettings(default_namespace="services", dry_run=False)
        client = KubernetesPlacementClient(
            settings=settings,
            apps_v1=mock_apps_v1,
            core_v1=mock_core_v1,
        )
        client._connected = True

        result = client.actuate_policy_decision(
            workload=self.workload,
            target_replicas=1,
            target_nodes=["ran-mec-edge-1"],
            scale_direction="DOWN",
            deschedule_nodes=["ran-mec-gnb-2"],
            node_scores={"ran-mec-edge-1": 0.85, "ran-mec-gnb-2": 0.45},
        )

        self.assertTrue(result.success)
        mock_core_v1.delete_namespaced_pod.assert_called_once_with(
            name="vllm-pod-gnb2",
            namespace="services",
        )
        mock_apps_v1.patch_namespaced_deployment.assert_called_once_with(
            name="vllm-edge-inference",
            namespace="services",
            body={"spec": {"replicas": 1}},
        )
        self.assertIn("Destroyed pod", result.message)

    def test_actuate_policy_decision_constant_replicas_migrates_node(self) -> None:
        """When scale_direction is NONE but target node changes, actuate_policy_decision patches nodeSelector."""
        mock_apps_v1 = MagicMock()
        mock_core_v1 = MagicMock()

        current_dep = MagicMock()
        current_dep.spec.replicas = 1
        current_dep.spec.template.spec.node_selector = {"kubernetes.io/hostname": "gnb-3"}
        mock_apps_v1.read_namespaced_deployment.return_value = current_dep

        settings = KubernetesSettings(default_namespace="services", dry_run=False)
        client = KubernetesPlacementClient(
            settings=settings,
            apps_v1=mock_apps_v1,
            core_v1=mock_core_v1,
        )
        client._connected = True

        result = client.actuate_policy_decision(
            workload=self.workload,
            target_replicas=1,
            target_nodes=["gnb-2"],
            scale_direction="NONE",
            deschedule_nodes=["gnb-3"],
            node_scores={"gnb-2": 0.78, "gnb-3": 0.56},
        )

        self.assertTrue(result.success)
        mock_apps_v1.patch_namespaced_deployment.assert_called_once_with(
            name="vllm-edge-inference",
            namespace="services",
            body={
                "spec": {
                    "template": {
                        "spec": {
                            "nodeSelector": {"kubernetes.io/hostname": "gnb-2"}
                        }
                    }
                }
            },
        )
        self.assertIn("nodeSelector -> {'kubernetes.io/hostname': 'gnb-2'}", result.message)
        # Relocation is a Deployment rollout, never a direct eviction of the
        # only serving pod before its replacement is ready.
        mock_core_v1.delete_namespaced_pod.assert_not_called()

    def test_actuate_policy_decision_clean_template_does_not_inject_hostname_pin(self) -> None:
        """When Deployment has clean nodeSelector={'hardware-type': 'gpu'}, scale_direction=NONE is a true noop."""
        mock_apps_v1 = MagicMock()
        mock_core_v1 = MagicMock()

        current_dep = MagicMock()
        current_dep.spec.replicas = 1
        current_dep.spec.template.spec.node_selector = {"hardware-type": "gpu"}
        mock_apps_v1.read_namespaced_deployment.return_value = current_dep

        settings = KubernetesSettings(default_namespace="services", dry_run=False)
        client = KubernetesPlacementClient(
            settings=settings,
            apps_v1=mock_apps_v1,
            core_v1=mock_core_v1,
        )
        client._connected = True

        result = client.actuate_policy_decision(
            workload=self.workload,
            target_replicas=1,
            target_nodes=["gnb-2"],
            scale_direction="NONE",
            deschedule_nodes=[],
            node_scores={"gnb-2": 0.78},
        )

        self.assertTrue(result.success)
        self.assertEqual(result.mechanism, "policy-actuation-noop")
        mock_apps_v1.patch_namespaced_deployment.assert_not_called()

    def test_traffic_locality_scorer_active_traffic(self) -> None:
        """TrafficLocalityScorer computes S_loc = lambda_n / sum(lambda) when traffic is active."""
        scorer = TrafficLocalityScorer()
        node_gnb3 = Node(
            name="gnb-3",
            tier="RAN-MEC",
            capacity=ResourceVector(cpu=16.0, ram=32.0, gpu=4608.0, vram=16.0),
            used=ResourceVector(cpu=4.0, ram=8.0, gpu=1000.0, vram=4.0),
            ue_arrival_rate_lambda=75.0,
        )
        node_gnb2 = Node(
            name="gnb-2",
            tier="RAN-MEC",
            capacity=ResourceVector(cpu=16.0, ram=32.0, gpu=4608.0, vram=16.0),
            used=ResourceVector(cpu=4.0, ram=8.0, gpu=1000.0, vram=4.0),
            ue_arrival_rate_lambda=25.0,
        )
        state = ClusterState.from_nodes(
            [node_gnb3, node_gnb2],
            mobility_metrics={
                "traffic_shares": {"gnb-3": 0.75, "gnb-2": 0.25},
                "total_lambda": 100.0,
            },
        )
        score_3 = scorer.score(node_gnb3, self.workload, state)
        score_2 = scorer.score(node_gnb2, self.workload, state)
        self.assertAlmostEqual(score_3, 0.75, places=3)
        self.assertAlmostEqual(score_2, 0.25, places=3)

    def test_traffic_locality_scorer_cold_start_zero_mobility(self) -> None:
        """When traffic is idle (lambda=0), scorer ignores mobility and assigns 0.0 to all nodes."""
        scorer = TrafficLocalityScorer()
        node_gnb3 = Node(
            name="gnb-3",
            tier="RAN-MEC",
            capacity=ResourceVector(cpu=16.0, ram=32.0, gpu=4608.0, vram=16.0),
            used=ResourceVector(cpu=4.0, ram=8.0, gpu=1000.0, vram=4.0),
            ue_arrival_rate_lambda=0.0,
        )
        node_gnb2 = Node(
            name="gnb-2",
            tier="RAN-MEC",
            capacity=ResourceVector(cpu=16.0, ram=32.0, gpu=4608.0, vram=16.0),
            used=ResourceVector(cpu=4.0, ram=8.0, gpu=1000.0, vram=4.0),
            ue_arrival_rate_lambda=0.0,
        )
        state = ClusterState.from_nodes(
            [node_gnb3, node_gnb2],
            mobility_metrics={
                "total_lambda": 0.0,
            },
        )
        score_3 = scorer.score(node_gnb3, self.workload, state)
        score_2 = scorer.score(node_gnb2, self.workload, state)
        self.assertAlmostEqual(score_3, 0.0, places=3)
        self.assertAlmostEqual(score_2, 0.0, places=3)

    def test_traffic_locality_scorer_workload_gnb_affinity(self) -> None:
        """Workload with explicit associated_gnb_id receives affinity bonus on matching node."""
        scorer = TrafficLocalityScorer(affinity_bonus=0.20)
        node_gnb3 = Node(
            name="gnb-3",
            tier="RAN-MEC",
            capacity=ResourceVector(cpu=16.0, ram=32.0, gpu=4608.0, vram=16.0),
            used=ResourceVector(cpu=4.0, ram=8.0, gpu=1000.0, vram=4.0),
        )
        node_gnb2 = Node(
            name="gnb-2",
            tier="RAN-MEC",
            capacity=ResourceVector(cpu=16.0, ram=32.0, gpu=4608.0, vram=16.0),
            used=ResourceVector(cpu=4.0, ram=8.0, gpu=1000.0, vram=4.0),
        )
        state = ClusterState.from_nodes([node_gnb3, node_gnb2])
        affinity_workload = Workload(
            name="vllm-edge-inference",
            namespace="services",
            requests=ResourceVector(cpu=2.0, ram=4.0, gpu=1000.0, vram=6.0),
            associated_gnb_id="gnb-3",
        )
        score_3 = scorer.score(node_gnb3, affinity_workload, state)
        score_2 = scorer.score(node_gnb2, affinity_workload, state)
        # Cold start 0.0 + 0.20 bonus = 0.20 for gnb-3 vs 0.00 for gnb-2
        self.assertAlmostEqual(score_3, 0.20, places=3)
        self.assertAlmostEqual(score_2, 0.00, places=3)

    def test_pipeline_breaks_resource_tie_using_traffic_locality(self) -> None:
        """When nodes have identical resource headroom, traffic locality breaks tie to serving gNB."""
        node_a = Node(
            name="gnb-3",
            tier="RAN-MEC",
            capacity=ResourceVector(cpu=16.0, ram=32.0, gpu=4608.0, vram=16.0),
            used=ResourceVector(cpu=4.0, ram=8.0, gpu=1000.0, vram=4.0),
            ue_arrival_rate_lambda=50.0,
        )
        node_b = Node(
            name="gnb-2",
            tier="RAN-MEC",
            capacity=ResourceVector(cpu=16.0, ram=32.0, gpu=4608.0, vram=16.0),
            used=ResourceVector(cpu=4.0, ram=8.0, gpu=1000.0, vram=4.0),
            ue_arrival_rate_lambda=10.0,
        )
        pipeline = (
            DecisionPipeline()
            .register_filter(CapacityFilter())
            .register_scorer(ResourceHeadroomScorer(), weight=0.70)
            .register_scorer(TrafficLocalityScorer(), weight=0.30)
        )
        result = pipeline.evaluate([node_a, node_b], self.workload)
        self.assertTrue(result.feasible)
        assert result.selected_node is not None
        # Both nodes have identical resource headroom, but gnb-3 has higher arrival rate (50 vs 10 req/s)
        self.assertEqual(result.selected_node.name, "gnb-3")


class TestSLOCollectorIdleSuppression(unittest.TestCase):
    """Verify SLOCollector correctly reports 0 latency when system is idle and ignores stale lifetime buckets."""

    def test_slo_collector_reports_zero_when_envoy_and_vllm_idle(self) -> None:
        from telemetry.slo_collector import SLOCollector
        from unittest.mock import patch

        collector = SLOCollector()
        with patch.object(collector, "_query_prometheus", return_value=[]), \
             patch.object(collector, "_scrape_vllm_direct_telemetry", return_value={
                 "p90": 4200.0,  # Stale cumulative lifetime histogram
                 "p50": 2800.0,
                 "mean": 2500.0,
                 "inflight": 0,   # Truly idle
                 "node_active": {},
                 "node_p90": {},
             }):
            snap = collector.collect()
            self.assertEqual(snap.p90_latency_ms, 0.0)
            self.assertEqual(snap.p50_latency_ms, 0.0)
            self.assertEqual(snap.mean_latency_ms, 0.0)
            self.assertEqual(snap.active_inflight_requests, 0)

    def test_slo_collector_accepts_fallback_when_vllm_has_active_inflight(self) -> None:
        from telemetry.slo_collector import SLOCollector
        from unittest.mock import patch

        collector = SLOCollector()
        with patch.object(collector, "_query_prometheus", return_value=[]), \
             patch.object(collector, "_scrape_vllm_direct_telemetry", return_value={
                 "p90": 3200.0,
                 "p50": 2100.0,
                 "mean": 2000.0,
                 "inflight": 6,   # Active requests in-flight!
                 "node_active": {"gnb-2": 6},
                 "node_p90": {"gnb-2": 3200.0},
             }):
            snap = collector.collect()
            self.assertEqual(snap.p90_latency_ms, 3200.0)
            self.assertEqual(snap.active_inflight_requests, 6)
            self.assertEqual(snap.node_active_inflight, {"gnb-2": 6})

    def test_slo_collector_ttft_mode_active_metric(self) -> None:
        from telemetry.slo_collector import SLOCollector
        from unittest.mock import patch

        collector = SLOCollector(metric_mode="ttft")
        with patch.object(collector, "_query_prometheus", return_value=[]), \
             patch.object(collector, "_scrape_vllm_direct_telemetry", return_value={
                 "p90": 3200.0,
                 "p50": 2100.0,
                 "mean": 2000.0,
                 "ttft_p90": 450.0,
                 "ttft_p50": 120.0,
                 "ttft_mean": 110.0,
                 "inflight": 4,
                 "node_active": {"gnb-3": 4},
                 "node_p90": {"gnb-3": 3200.0},
                 "node_ttft_p90": {"gnb-3": 450.0},
             }):
            snap = collector.collect()
            # Active metric in TTFT mode is TTFT
            self.assertEqual(snap.active_metric, "ttft")
            self.assertEqual(snap.p90_latency_ms, 450.0)
            self.assertEqual(snap.p50_latency_ms, 120.0)
            self.assertEqual(snap.mean_latency_ms, 110.0)
            # RTT metrics are also preserved
            self.assertEqual(snap.rtt_p90_ms, 3200.0)
            self.assertEqual(snap.rtt_p50_ms, 2100.0)
            self.assertEqual(snap.ttft_p90_ms, 450.0)
            self.assertEqual(snap.ttft_p50_ms, 120.0)
            self.assertEqual(snap.node_p90_latency_ms, {"gnb-3": 450.0})
            self.assertEqual(snap.node_p90_ttft_ms, {"gnb-3": 450.0})
            self.assertEqual(snap.node_p90_rtt_ms, {"gnb-3": 3200.0})

    def test_cli_ttft_argument_parsing(self) -> None:
        import sys
        from unittest.mock import patch
        from main import parse_args

        with patch.object(sys, "argv", ["main.py", "--metric", "ttft", "--slo-ms", "1500"]):
            args = parse_args()
            self.assertEqual(args.metric, "ttft")
            self.assertFalse(args.use_ttft)
            self.assertEqual(args.slo_ms, 1500.0)

        with patch.object(sys, "argv", ["main.py", "--use-ttft", "--slo-ms", "500"]):
            args = parse_args()
            self.assertTrue(args.use_ttft)
            self.assertEqual(args.slo_ms, 500.0)

    def test_slo_collector_delta_scraping(self) -> None:
        from telemetry.slo_collector import SLOCollector
        from unittest.mock import patch, MagicMock
        import io

        collector = SLOCollector(metric_mode="ttft")
        collector._discover_ready_vllm_pod_endpoints = MagicMock(
            return_value=[("gnb-3", "http://10.42.2.10:8000/metrics")]
        )

        scrape_1_text = (
            "vllm:num_requests_running 0.0\n"
            "vllm:num_requests_waiting 0.0\n"
            'vllm:e2e_request_latency_seconds_bucket{le="1.0"} 10.0\n'
            'vllm:e2e_request_latency_seconds_bucket{le="+Inf"} 10.0\n'
            "vllm:e2e_request_latency_seconds_count 10.0\n"
            "vllm:e2e_request_latency_seconds_sum 8.0\n"
            'vllm:time_to_first_token_seconds_bucket{le="0.1"} 10.0\n'
            'vllm:time_to_first_token_seconds_bucket{le="+Inf"} 10.0\n'
            "vllm:time_to_first_token_seconds_count 10.0\n"
            "vllm:time_to_first_token_seconds_sum 0.8\n"
        )

        scrape_2_text = (
            "vllm:num_requests_running 1.0\n"
            "vllm:num_requests_waiting 0.0\n"
            'vllm:e2e_request_latency_seconds_bucket{le="1.0"} 12.0\n'
            'vllm:e2e_request_latency_seconds_bucket{le="+Inf"} 12.0\n'
            "vllm:e2e_request_latency_seconds_count 12.0\n"
            "vllm:e2e_request_latency_seconds_sum 9.6\n"
            'vllm:time_to_first_token_seconds_bucket{le="0.1"} 11.0\n'
            'vllm:time_to_first_token_seconds_bucket{le="0.2"} 12.0\n'
            'vllm:time_to_first_token_seconds_bucket{le="+Inf"} 12.0\n'
            "vllm:time_to_first_token_seconds_count 12.0\n"
            "vllm:time_to_first_token_seconds_sum 1.05\n"
        )

        # Scrape 1: Idle pod (inflight=0). Ignores cumulative historical counts.
        mock_resp_1 = MagicMock()
        mock_resp_1.read.return_value = scrape_1_text.encode("utf-8")
        mock_resp_1.__enter__.return_value = mock_resp_1

        with patch("urllib.request.urlopen", return_value=mock_resp_1):
            res1 = collector._scrape_vllm_direct_telemetry()
            self.assertEqual(res1["inflight"], 0)
            self.assertEqual(res1["ttft_p90"], 0.0)
            self.assertEqual(res1["p90"], 0.0)
            self.assertIn("gnb-3:http://10.42.2.10:8000/metrics", collector._prev_vllm_hist)

        # Scrape 2: Active pod (inflight=1, delta_count=2 completed).
        mock_resp_2 = MagicMock()
        mock_resp_2.read.return_value = scrape_2_text.encode("utf-8")
        mock_resp_2.__enter__.return_value = mock_resp_2

        with patch("urllib.request.urlopen", return_value=mock_resp_2):
            res2 = collector._scrape_vllm_direct_telemetry()
            self.assertEqual(res2["inflight"], 1)
            # Delta TTFT count is 2 (from 10 to 12). 1 request at <=0.1s, 1 request at <=0.2s.
            # P90 of 2 requests = 0.2s * 1000 = 200 ms.
            self.assertEqual(res2["ttft_p90"], 200.0)
            self.assertEqual(res2["p90"], 1000.0)
            self.assertEqual(res2["node_active"], {"gnb-3": 1})
            self.assertEqual(res2["node_ttft_p90"], {"gnb-3": 200.0})


if __name__ == "__main__":
    unittest.main()

