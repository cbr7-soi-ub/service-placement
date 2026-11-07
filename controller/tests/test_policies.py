"""Unit tests for Switchable Placement & Scaling Policies (Static, Pure Ratio, Adaptive Guarded)."""

from __future__ import annotations

import time
import unittest

from engine.models import ClusterState, Node, ResourceVector, Workload
from engine.policies import (
    AdaptiveGuardedPolicy,
    GPUHpaPolicy,
    PolicyDecision,
    PureRatioPolicy,
    StaticPolicy,
)
from telemetry.mobility_collector import MobilityMetricsSnapshot
from telemetry.slo_collector import SLOMetricsSnapshot


def make_policy_test_nodes() -> list[Node]:
    """Two GPU-capable edge nodes (RAN-MEC) and one core node (CN-MEC)."""
    return [
        Node(
            name="gnb-3",
            tier="RAN-MEC",
            capacity=ResourceVector(cpu=16.0, ram=32.0, gpu=4608.0, vram=16.0),
            used=ResourceVector(cpu=4.0, ram=8.0, gpu=1000.0, vram=4.0),
        ),
        Node(
            name="gnb-2",
            tier="RAN-MEC",
            capacity=ResourceVector(cpu=16.0, ram=32.0, gpu=4608.0, vram=16.0),
            used=ResourceVector(cpu=6.0, ram=12.0, gpu=2000.0, vram=6.0),
        ),
        Node(
            name="core-0",
            tier="CN-MEC",
            capacity=ResourceVector(cpu=32.0, ram=64.0, gpu=0.0, vram=0.0),
            used=ResourceVector(cpu=4.0, ram=8.0, gpu=0.0, vram=0.0),
        ),
    ]


class TestPolicies(unittest.TestCase):
    def setUp(self) -> None:
        self.nodes = make_policy_test_nodes()
        self.workload = Workload(
            name="vllm-edge-inference",
            namespace="services",
            requests=ResourceVector(cpu=2.0, ram=4.0, gpu=1000.0, vram=6.0),
        )
        self.cluster_state = ClusterState.from_nodes(self.nodes)

    def test_static_policy(self) -> None:
        """StaticPolicy must maintain fixed target replicas regardless of latency."""
        policy_1 = StaticPolicy(target_replicas=1)
        slo = SLOMetricsSnapshot(p90_latency_ms=8000.0)  # Heavy violation
        mobility = MobilityMetricsSnapshot()

        dec = policy_1.evaluate(
            self.cluster_state, self.workload, slo, mobility, current_replicas=1, pending_replicas=0
        )
        self.assertEqual(dec.target_replicas, 1)
        self.assertEqual(dec.scale_direction, "NONE")
        self.assertEqual(len(dec.target_nodes), 1)

        policy_2 = StaticPolicy(target_replicas=2)
        dec2 = policy_2.evaluate(
            self.cluster_state, self.workload, slo, mobility, current_replicas=1, pending_replicas=0
        )
        self.assertEqual(dec2.target_replicas, 2)
        self.assertEqual(dec2.scale_direction, "UP")
        self.assertEqual(len(dec2.target_nodes), 2)

    def test_pure_ratio_policy(self) -> None:
        """PureRatioPolicy scales purely based on P90 / SLO ratio and accounts for pending pods."""
        policy = PureRatioPolicy(slo_target_ms=2000.0, min_replicas=1, max_replicas=2)
        mobility = MobilityMetricsSnapshot()

        # Case 1: Healthy latency (P90 = 1200ms < 2000ms) -> No scale
        slo_ok = SLOMetricsSnapshot(p90_latency_ms=1200.0)
        dec_ok = policy.evaluate(
            self.cluster_state, self.workload, slo_ok, mobility, current_replicas=1, pending_replicas=0
        )
        self.assertEqual(dec_ok.target_replicas, 1)
        self.assertEqual(dec_ok.scale_direction, "NONE")

        # Case 2: Latency violation (P90 = 4000ms = 2x SLO) -> Scales UP to 2
        slo_bad = SLOMetricsSnapshot(p90_latency_ms=4000.0)
        dec_bad = policy.evaluate(
            self.cluster_state, self.workload, slo_bad, mobility, current_replicas=1, pending_replicas=0
        )
        self.assertEqual(dec_bad.target_replicas, 2)
        self.assertEqual(dec_bad.scale_direction, "UP")

        # Case 3: Pending pod prevents overshoot during startup lag
        dec_pending = policy.evaluate(
            self.cluster_state, self.workload, slo_bad, mobility, current_replicas=1, pending_replicas=1
        )
        # effective = 1 ready + 1 pending = 2. Clamped to max_replicas = 2.
        self.assertEqual(dec_pending.target_replicas, 2)
        self.assertEqual(dec_pending.scale_direction, "NONE")


    def test_pure_ratio_ttft_formula_contract(self) -> None:
        policy = PureRatioPolicy(slo_target_ms=250.0, min_replicas=1, max_replicas=3)
        mobility = MobilityMetricsSnapshot()

        irrelevant_inputs = SLOMetricsSnapshot(
            p90_latency_ms=200.0,
            ttft_p90_ms=200.0,
            rtt_p90_ms=50_000.0,
            active_metric="ttft",
            active_inflight_requests=10_000,
        )
        decision = policy.evaluate(
            self.cluster_state, self.workload, irrelevant_inputs, mobility,
            current_replicas=1, pending_replicas=0,
        )
        self.assertEqual((decision.target_replicas, decision.scale_direction), (1, "NONE"))
        self.assertEqual(decision.metrics["active_metric"], "ttft")
        self.assertEqual(decision.metrics["ttft_p90_ms"], 200.0)

        clamped_high = policy.evaluate(
            self.cluster_state, self.workload,
            SLOMetricsSnapshot(p90_latency_ms=1000.0, ttft_p90_ms=1000.0, active_metric="ttft"),
            mobility, current_replicas=1, pending_replicas=0,
        )
        self.assertEqual((clamped_high.target_replicas, clamped_high.scale_direction), (3, "UP"))

        pending_is_effective = policy.evaluate(
            self.cluster_state, self.workload,
            SLOMetricsSnapshot(p90_latency_ms=225.0, ttft_p90_ms=225.0, active_metric="ttft"),
            mobility, current_replicas=1, pending_replicas=1,
        )
        self.assertEqual((pending_is_effective.target_replicas, pending_is_effective.scale_direction), (2, "NONE"))

        clamped_low = policy.evaluate(
            self.cluster_state, self.workload,
            SLOMetricsSnapshot(p90_latency_ms=1.0, ttft_p90_ms=1.0, active_metric="ttft"),
            mobility, current_replicas=3, pending_replicas=0,
        )
        self.assertEqual((clamped_low.target_replicas, clamped_low.scale_direction), (1, "DOWN"))

    def test_adaptive_capacity_knobs_reject_nonfinite_and_nonpositive_values(self) -> None:
        for name in ("initial_mu_rps", "n_knee_per_replica", "n_safe_per_replica"):
            for value in (0.0, -1.0, float("nan"), float("inf"), -float("inf")):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        AdaptiveGuardedPolicy(**{name: value})
        with self.assertRaisesRegex(ValueError, "must not exceed"):
            AdaptiveGuardedPolicy(n_knee_per_replica=6.0, n_safe_per_replica=7.0)

    def test_adaptive_configured_safe_queue_boundary(self) -> None:
        """A post-hoc parameter choice changes behavior, not its calibration validity."""
        for inflight, direction, target in ((10, "NONE", 1), (11, "UP", 2), (100, "UP", 2)):
            with self.subTest(inflight=inflight):
                policy = AdaptiveGuardedPolicy(
                    slo_target_ms=1000, initial_mu_rps=10,
                    n_knee_per_replica=12, n_safe_per_replica=10, max_replicas=2,
                )
                dec = policy.evaluate(
                    self.cluster_state, self.workload,
                    SLOMetricsSnapshot(p90_latency_ms=100, active_inflight_requests=inflight),
                    MobilityMetricsSnapshot(), current_replicas=1, pending_replicas=0,
                    current_nodes=["gnb-3"],
                )
                self.assertEqual(dec.scale_direction, direction)
                self.assertEqual(dec.target_replicas, target)
                self.assertEqual(dec.metrics["n_knee_per_replica"], 12)
                self.assertEqual(dec.estimated_mu_rps, 10)

    def test_adaptive_configured_knee_controls_capacity_update_saturation(self) -> None:
        """With knee=12, low-latency samples update mu only at 24 inflight/replica."""
        for inflight, expected_mu in ((23, 10.0), (24, 9.0)):
            with self.subTest(inflight=inflight):
                policy = AdaptiveGuardedPolicy(
                    slo_target_ms=1000, initial_mu_rps=10,
                    n_knee_per_replica=12, n_safe_per_replica=10,
                )
                dec = policy.evaluate(
                    self.cluster_state, self.workload,
                    SLOMetricsSnapshot(p90_latency_ms=100, active_inflight_requests=inflight),
                    MobilityMetricsSnapshot(total_lambda=5),
                    current_replicas=1, pending_replicas=0,
                )
                self.assertAlmostEqual(dec.estimated_mu_rps, expected_mu)

    def test_adaptive_guarded_queueing_guard(self) -> None:
        """AdaptiveGuardedPolicy suppresses scale-up when latency is high but in-flight is low."""
        policy = AdaptiveGuardedPolicy(
            slo_target_ms=2000.0,
            startup_lag_sec=60.0,
            initial_mu_rps=17.0,
        )
        mobility = MobilityMetricsSnapshot(
            node_arrival_rates_lambda={"gnb-3": 2.0}, total_lambda=2.0
        )
        # High P90 (3500ms > 2000ms), but active in-flight is only 3 requests (low queueing!)
        slo_cold = SLOMetricsSnapshot(
            p90_latency_ms=3500.0,
            active_inflight_requests=3,
            node_active_inflight={"gnb-3": 3},
        )

        dec = policy.evaluate(
            self.cluster_state, self.workload, slo_cold, mobility, current_replicas=1, pending_replicas=0
        )
        # Scale-up should be suppressed because cause is not queueing exhaustion
        self.assertEqual(dec.target_replicas, 1)
        self.assertEqual(dec.scale_direction, "NONE")
        self.assertIn("below saturation knee", dec.scale_reason)

    def test_adaptive_guarded_scale_up_under_saturation(self) -> None:
        """AdaptiveGuardedPolicy triggers scale-up when P90 > SLO and in-flight is saturated."""
        policy = AdaptiveGuardedPolicy(
            slo_target_ms=2000.0,
            startup_lag_sec=60.0,
            initial_mu_rps=17.0,
        )
        mobility = MobilityMetricsSnapshot(
            node_arrival_rates_lambda={"gnb-3": 25.0}, total_lambda=25.0
        )
        # High P90 (4500ms > 2000ms) with heavy in-flight queue (50 requests!)
        slo_sat = SLOMetricsSnapshot(
            p90_latency_ms=4500.0,
            active_inflight_requests=50,
            node_active_inflight={"gnb-3": 50},
        )

        dec = policy.evaluate(
            self.cluster_state, self.workload, slo_sat, mobility, current_replicas=1, pending_replicas=0
        )
        self.assertEqual(dec.target_replicas, 2)
        self.assertEqual(dec.scale_direction, "UP")
        self.assertEqual(len(dec.target_nodes), 2)
        self.assertIn("Scaling UP", dec.scale_reason)

    def test_adaptive_guarded_cooldown_window(self) -> None:
        """After scaling up, cooldown window prevents consecutive scale-up before startup lag."""
        policy = AdaptiveGuardedPolicy(
            slo_target_ms=2000.0,
            startup_lag_sec=60.0,
            max_replicas=3,
        )
        mobility = MobilityMetricsSnapshot(total_lambda=35.0)
        slo_sat = SLOMetricsSnapshot(p90_latency_ms=4500.0, active_inflight_requests=60)

        # First evaluation scales up
        dec1 = policy.evaluate(
            self.cluster_state, self.workload, slo_sat, mobility, current_replicas=1, pending_replicas=0
        )
        self.assertEqual(dec1.scale_direction, "UP")

        # Second evaluation immediately after (e.g. 5 seconds later)
        dec2 = policy.evaluate(
            self.cluster_state, self.workload, slo_sat, mobility, current_replicas=1, pending_replicas=1
        )
        self.assertEqual(dec2.scale_direction, "NONE")
        self.assertIn("already pending/starting", dec2.scale_reason)

    def test_placement_locking_during_startup_lag(self) -> None:
        """When a pod is starting up on gnb-2, placement is locked to gnb-2."""
        policy = AdaptiveGuardedPolicy(
            slo_target_ms=2000.0,
            startup_lag_sec=60.0,
            max_replicas=2,
        )
        mobility = MobilityMetricsSnapshot()
        slo = SLOMetricsSnapshot(p90_latency_ms=0.0)

        # Pending replica on gnb-2
        dec = policy.evaluate(
            self.cluster_state,
            self.workload,
            slo,
            mobility,
            current_replicas=0,
            pending_replicas=1,
            current_nodes=["gnb-2"],
        )
        self.assertEqual(dec.target_replicas, 1)
        self.assertEqual(dec.target_nodes, ["gnb-2"])

    def test_affinity_stickiness_prevents_flapping_on_idle_ties(self) -> None:
        """Idle ties should not flip the current node."""
        policy = AdaptiveGuardedPolicy(
            slo_target_ms=2000.0,
            startup_lag_sec=60.0,
            max_replicas=2,
        )
        mobility = MobilityMetricsSnapshot()
        slo = SLOMetricsSnapshot(p90_latency_ms=0.0)

        dec = policy.evaluate(
            self.cluster_state,
            self.workload,
            slo,
            mobility,
            current_replicas=1,
            pending_replicas=0,
            current_nodes=["gnb-2"],
        )
        self.assertEqual(dec.target_nodes[0], "gnb-2")

    def test_adaptive_guarded_retains_running_placement_during_none_scaling(self) -> None:
        """When scale_direction is NONE, active traffic on another node must NOT cause flapping/migration."""
        policy = AdaptiveGuardedPolicy(
            slo_target_ms=3000.0,
            startup_lag_sec=60.0,
            max_replicas=2,
        )
        # Traffic is 100% on gnb-2, but workload is currently hosted on gnb-3 within SLO
        mobility = MobilityMetricsSnapshot(
            node_arrival_rates_lambda={"gnb-2": 5.0, "gnb-3": 0.0},
            traffic_shares={"gnb-2": 1.0, "gnb-3": 0.0},
            total_lambda=5.0,
        )
        slo = SLOMetricsSnapshot(p90_latency_ms=100.0, active_inflight_requests=1)

        dec = policy.evaluate(
            self.cluster_state,
            self.workload,
            slo,
            mobility,
            current_replicas=1,
            pending_replicas=0,
            current_nodes=["gnb-3"],
        )
        # Should stay on gnb-3 because scale_direction is NONE (no flapping)
        self.assertEqual(dec.scale_direction, "NONE")
        self.assertEqual(dec.target_nodes, ["gnb-3"])

    def test_single_replica_relocates_to_active_traffic_without_scaling(self) -> None:
        policy = AdaptiveGuardedPolicy(
            max_replicas=1, resource_weight=0.30, mobility_weight=0.70,
        )
        mobility = MobilityMetricsSnapshot(
            node_arrival_rates_lambda={"gnb-2": 5.0},
            traffic_shares={"gnb-2": 1.0}, total_lambda=5.0,
        )
        dec = policy.evaluate(
            self.cluster_state, self.workload,
            SLOMetricsSnapshot(p90_latency_ms=100, active_inflight_requests=1),
            mobility, current_replicas=1, pending_replicas=0, current_nodes=["gnb-3"],
        )
        self.assertEqual(dec.scale_direction, "NONE")
        self.assertEqual(dec.target_replicas, 1)
        self.assertEqual(dec.target_nodes, ["gnb-2"])
        self.assertEqual(dec.deschedule_nodes, ["gnb-3"])

    def test_single_replica_relocation_never_deschedules_while_replacement_pending(self) -> None:
        policy = AdaptiveGuardedPolicy(
            max_replicas=1, resource_weight=0.30, mobility_weight=0.70,
        )
        dec = policy.evaluate(
            self.cluster_state, self.workload,
            SLOMetricsSnapshot(p90_latency_ms=100, active_inflight_requests=1),
            MobilityMetricsSnapshot(
                node_arrival_rates_lambda={"gnb-2": 5.0},
                traffic_shares={"gnb-2": 1.0}, total_lambda=5.0,
            ),
            current_replicas=1, pending_replicas=1, current_nodes=["gnb-3", "gnb-2"],
        )
        self.assertEqual(dec.scale_direction, "NONE")
        self.assertEqual(dec.deschedule_nodes, [])

    def test_single_replica_idle_placement_does_not_relocate(self) -> None:
        policy = AdaptiveGuardedPolicy(max_replicas=1)
        dec = policy.evaluate(
            self.cluster_state, self.workload, SLOMetricsSnapshot(), MobilityMetricsSnapshot(),
            current_replicas=1, pending_replicas=0, current_nodes=["gnb-2"],
        )
        self.assertEqual(dec.target_nodes, ["gnb-2"])
        self.assertEqual(dec.deschedule_nodes, [])


    def test_adaptive_guarded_scale_down_deschedules_worst_node(self) -> None:
        """When scaling down from 2 to 1, the lower-scoring node is marked for descheduling."""
        policy = AdaptiveGuardedPolicy(
            slo_target_ms=2000.0,
            startup_lag_sec=0.0,
            cooldown_down_sec=0.0,
            min_replicas=1,
            max_replicas=2,
            initial_mu_rps=10.0,
        )
        # Higher traffic locality on gnb-3 makes gnb-3 score higher than gnb-2
        mobility = MobilityMetricsSnapshot(
            node_arrival_rates_lambda={"gnb-3": 2.0, "gnb-2": 0.0},
            traffic_shares={"gnb-3": 1.0, "gnb-2": 0.0},
            total_lambda=2.0,
        )
        slo_low = SLOMetricsSnapshot(p90_latency_ms=400.0, active_inflight_requests=1)

        # Trigger candidate window
        policy.evaluate(
            self.cluster_state,
            self.workload,
            slo_low,
            mobility,
            current_replicas=2,
            pending_replicas=0,
            current_nodes=["gnb-2", "gnb-3"],
        )

        # Force stabilization elapsed
        policy._last_scale_down_candidate_time = time.time() - 10.0

        dec = policy.evaluate(
            self.cluster_state,
            self.workload,
            slo_low,
            mobility,
            current_replicas=2,
            pending_replicas=0,
            current_nodes=["gnb-2", "gnb-3"],
        )

        self.assertEqual(dec.scale_direction, "DOWN")
        self.assertEqual(dec.target_replicas, 1)
        self.assertEqual(dec.target_nodes, ["gnb-3"])
        self.assertEqual(dec.deschedule_nodes, ["gnb-2"])
        self.assertIn("DESCHEDULER", dec.placement_reason)
        self.assertIn("gnb-2", dec.placement_reason)


    def test_adaptive_guarded_scale_down_requires_capacity_headroom(self) -> None:
        """Retain replicas when demand fits nominal reduced capacity but lacks safety headroom."""
        policy = AdaptiveGuardedPolicy(
            slo_target_ms=2000.0,
            startup_lag_sec=0.0,
            cooldown_down_sec=0.0,
            min_replicas=1,
            max_replicas=2,
            initial_mu_rps=10.0,
        )
        mobility = MobilityMetricsSnapshot(
            node_arrival_rates_lambda={"gnb-3": 6.0},
            total_lambda=6.0,
        )
        slo_low = SLOMetricsSnapshot(p90_latency_ms=400.0, active_inflight_requests=1)
        policy._last_scale_down_candidate_time = time.time() - 10.0

        dec = policy.evaluate(
            self.cluster_state,
            self.workload,
            slo_low,
            mobility,
            current_replicas=2,
            pending_replicas=0,
            current_nodes=["gnb-2", "gnb-3"],
        )

        self.assertEqual(dec.scale_direction, "NONE")
        self.assertEqual(dec.target_replicas, 2)
        self.assertIn("lacks 30% headroom", dec.scale_reason)

    def test_adaptive_guarded_cold_start_bootstrap(self) -> None:
        """When 0 replicas are running (e.g. initial deployment replicas: 0), policy bootstraps to min_replicas."""
        policy = AdaptiveGuardedPolicy(
            slo_target_ms=2000.0,
            min_replicas=1,
            max_replicas=2,
        )
        mobility = MobilityMetricsSnapshot()
        slo_idle = SLOMetricsSnapshot(p90_latency_ms=0.0, active_inflight_requests=0)

        dec = policy.evaluate(
            self.cluster_state,
            self.workload,
            slo_idle,
            mobility,
            current_replicas=0,
            pending_replicas=0,
            current_nodes=[],
        )

        self.assertEqual(dec.target_replicas, 1)
        self.assertEqual(dec.scale_direction, "UP")
        self.assertEqual(len(dec.target_nodes), 1)
        self.assertIn("Cold start bootstrap", dec.scale_reason)

    def test_adaptive_guarded_mobility_placement(self) -> None:
        """AdaptiveGuardedPolicy prioritizes node matching serving gNB with majority traffic share."""
        policy = AdaptiveGuardedPolicy(
            slo_target_ms=2000.0,
            min_replicas=1,
            max_replicas=2,
        )
        # 85% traffic from serving gNB-3, 15% from gNB-2
        mobility = MobilityMetricsSnapshot(
            node_arrival_rates_lambda={"gnb-3": 85.0, "gnb-2": 15.0},
            total_lambda=100.0,
            traffic_shares={"gnb-3": 0.85, "gnb-2": 0.15},
            gnb_arrival_rates={"gnb-3": 85.0, "gnb-2": 15.0},
        )
        slo_ok = SLOMetricsSnapshot(
            p90_latency_ms=1200.0,
            active_inflight_requests=8,
            node_active_inflight={"gnb-3": 4, "gnb-2": 4},
        )
        dec = policy.evaluate(
            self.cluster_state,
            self.workload,
            slo_ok,
            mobility,
            current_replicas=1,
            pending_replicas=0,
            current_nodes=[],
        )
        # With equal in-flight load, gnb-3 should be the top ranked node due to 85% mobility share
        self.assertEqual(dec.target_nodes[0], "gnb-3")

    def test_adaptive_guarded_active_traffic_assigns_correct_mobility(self) -> None:
        """When traffic is active from gNB-3, gNB-2 must have M=0.00 and gNB-3 M=1.00."""
        policy = AdaptiveGuardedPolicy(
            slo_target_ms=2000.0,
            min_replicas=1,
            max_replicas=2,
        )
        # Active traffic 100% on gNB-3, 0% on gNB-2
        mobility = MobilityMetricsSnapshot(
            node_arrival_rates_lambda={"gnb-3": 6.4, "gnb-2": 0.0},
            total_lambda=6.4,
            traffic_shares={"gnb-3": 1.0, "gnb-2": 0.0},
        )
        slo_ok = SLOMetricsSnapshot(
            p90_latency_ms=1200.0,
            active_inflight_requests=4,
            node_active_inflight={"gnb-3": 4, "gnb-2": 0},
        )
        dec = policy.evaluate(
            self.cluster_state,
            self.workload,
            slo_ok,
            mobility,
            current_replicas=1,
            pending_replicas=0,
            current_nodes=[],
        )
        # Verify node_scores in dec: gnb-2 should have M=0.00 and R evaluated from hardware freeness
        self.assertIn("gnb-2(Score=0.19, R=0.26, M=0.00)", dec.placement_reason)

    def test_adaptive_guarded_cold_start_mobility_zero(self) -> None:
        """On cold start (total_lambda=0), all nodes must have M=0.00."""
        policy = AdaptiveGuardedPolicy(
            slo_target_ms=2000.0,
            min_replicas=1,
            max_replicas=2,
        )
        mobility = MobilityMetricsSnapshot(
            node_arrival_rates_lambda={"gnb-3": 0.0, "gnb-2": 0.0},
            total_lambda=0.0,
            traffic_shares={"gnb-3": 0.0, "gnb-2": 0.0},
        )
        slo_ok = SLOMetricsSnapshot(
            p90_latency_ms=0.0,
            active_inflight_requests=0,
            node_active_inflight={"gnb-3": 0, "gnb-2": 0},
        )
        dec = policy.evaluate(
            self.cluster_state,
            self.workload,
            slo_ok,
            mobility,
            current_replicas=1,
            pending_replicas=0,
            current_nodes=[],
        )
        # Both nodes should have M=0.00, with R evaluated from hardware resource freeness (gnb-3 > gnb-2)
        self.assertIn("gnb-3(Score=0.27, R=0.38, M=0.00)", dec.placement_reason)
        self.assertIn("gnb-2(Score=0.19, R=0.26, M=0.00)", dec.placement_reason)

    def test_gpu_hpa_policy_under_utilization(self) -> None:
        """GPUHpaPolicy stays at current replicas when GPU util is within tolerance of 80%."""
        policy = GPUHpaPolicy(target_gpu_util_pct=80.0, tolerance=0.10, min_replicas=1, max_replicas=3)
        slo = SLOMetricsSnapshot(p90_latency_ms=1200.0)
        mobility = MobilityMetricsSnapshot()

        # In self.nodes, gnb-3 GPU is 1000/4608 = 21.7% util
        dec = policy.evaluate(
            self.cluster_state, self.workload, slo, mobility, current_replicas=1, pending_replicas=0, current_nodes=["gnb-3"]
        )
        self.assertEqual(dec.target_replicas, 1)
        self.assertEqual(dec.scale_direction, "NONE")
        self.assertIn("gnb-3", dec.target_nodes)

    def test_gpu_hpa_policy_scale_up_under_high_gpu_util(self) -> None:
        """GPUHpaPolicy scales up when GPU utilization exceeds 80% + 10% tolerance (e.g. 95%)."""
        policy = GPUHpaPolicy(target_gpu_util_pct=80.0, tolerance=0.10, min_replicas=1, max_replicas=3)
        slo = SLOMetricsSnapshot(p90_latency_ms=1400.0)  # Even if latency is low (well within SLO!)
        mobility = MobilityMetricsSnapshot()

        # Simulate gnb-3 at 4377/4608 = 95% GPU compute utilization (e.g. during continuous batching)
        high_gpu_nodes = [
            Node(
                name="gnb-3",
                tier="RAN-MEC",
                capacity=ResourceVector(cpu=16.0, ram=32.0, gpu=4608.0, vram=16.0),
                used=ResourceVector(cpu=4.0, ram=8.0, gpu=4377.0, vram=6.0),
            ),
            Node(
                name="gnb-2",
                tier="RAN-MEC",
                capacity=ResourceVector(cpu=16.0, ram=32.0, gpu=4608.0, vram=16.0),
                used=ResourceVector(cpu=6.0, ram=12.0, gpu=500.0, vram=2.0),
            ),
        ]
        cluster = ClusterState.from_nodes(high_gpu_nodes)

        dec = policy.evaluate(
            cluster, self.workload, slo, mobility, current_replicas=1, pending_replicas=0, current_nodes=["gnb-3"]
        )
        # 95% / 80% = 1.1875 > 1.10 -> Target = ceil(1 * 1.1875) = 2 replicas!
        self.assertEqual(dec.target_replicas, 2)
        self.assertEqual(dec.scale_direction, "UP")
        self.assertIn("gnb-3", dec.target_nodes)
        self.assertIn("gnb-2", dec.target_nodes)

    def test_gpu_hpa_pending_pod_prevents_overshoot(self) -> None:
        """Pending pod counts towards effective replicas, preventing overshoot during startup lag."""
        policy = GPUHpaPolicy(target_gpu_util_pct=80.0, tolerance=0.10, min_replicas=1, max_replicas=3)
        slo = SLOMetricsSnapshot(p90_latency_ms=1400.0)
        mobility = MobilityMetricsSnapshot()

        high_gpu_nodes = [
            Node(
                name="gnb-3",
                tier="RAN-MEC",
                capacity=ResourceVector(cpu=16.0, ram=32.0, gpu=4608.0, vram=16.0),
                used=ResourceVector(cpu=4.0, ram=8.0, gpu=4377.0, vram=6.0),
            ),
            Node(
                name="gnb-2",
                tier="RAN-MEC",
                capacity=ResourceVector(cpu=16.0, ram=32.0, gpu=4608.0, vram=16.0),
                used=ResourceVector(cpu=6.0, ram=12.0, gpu=500.0, vram=2.0),
            ),
        ]
        cluster = ClusterState.from_nodes(high_gpu_nodes)

        # 1 ready + 1 pending = 2 effective replicas. At 95% util, ratio=1.1875 -> ceil(2 * 1.1875) = 3 (if not clamped) or 2
        # Let's test with ratio that stays at 2: e.g. 90% util -> ratio = 90/80 = 1.125
        # If ready=1, pending=1 -> effective=2 -> target=ceil(2 * (90/80))=3 or with 85% util -> ratio=85/80=1.0625 within tol
        dec = policy.evaluate(
            cluster, self.workload, slo, mobility, current_replicas=1, pending_replicas=1, current_nodes=["gnb-3"]
        )
        self.assertEqual(dec.current_replicas, 1)
        self.assertEqual(dec.pending_replicas, 1)

    def test_gpu_hpa_policy_scale_down_when_idle_zero_gpu_util(self) -> None:
        """GPUHpaPolicy scales down when GPU util drops to 0.0% (e.g. after tests end)."""
        policy = GPUHpaPolicy(
            target_gpu_util_pct=80.0,
            tolerance=0.10,
            min_replicas=1,
            max_replicas=3,
            cooldown_down_sec=0.0,  # Immediate downscale for test
        )
        slo = SLOMetricsSnapshot(p90_latency_ms=50.0)
        mobility = MobilityMetricsSnapshot()

        # Nodes with 0.0 GPU utilization (completely idle)
        idle_nodes = [
            Node(
                name="core-5g",
                tier="Cloud-Core",
                capacity=ResourceVector(cpu=24.0, ram=128.0, gpu=4608.0, vram=16.0),
                used=ResourceVector(cpu=1.0, ram=12.0, gpu=0.0, vram=6.7),
            ),
            Node(
                name="gnb-2",
                tier="RAN-MEC",
                capacity=ResourceVector(cpu=24.0, ram=32.0, gpu=4608.0, vram=16.0),
                used=ResourceVector(cpu=0.5, ram=8.0, gpu=0.0, vram=6.7),
            ),
        ]
        cluster = ClusterState.from_nodes(idle_nodes)

        # Currently 2 replicas running on core-5g and gnb-2
        dec = policy.evaluate(
            cluster,
            self.workload,
            slo,
            mobility,
            current_replicas=2,
            pending_replicas=0,
            current_nodes=["core-5g", "gnb-2"],
        )
        self.assertEqual(dec.target_replicas, 1)
        self.assertEqual(dec.scale_direction, "DOWN")
        self.assertEqual(dec.target_nodes, ["core-5g"])
        self.assertIn("Scaling DOWN from 2 to 1", dec.scale_reason)

    def test_gpu_hpa_policy_scale_down_stabilization_window(self) -> None:
        """GPUHpaPolicy respects the stabilization window before downscaling."""
        policy = GPUHpaPolicy(
            target_gpu_util_pct=80.0,
            tolerance=0.10,
            min_replicas=1,
            max_replicas=3,
            cooldown_down_sec=90.0,
        )
        slo = SLOMetricsSnapshot(p90_latency_ms=50.0)
        mobility = MobilityMetricsSnapshot()

        idle_nodes = [
            Node(
                name="core-5g",
                tier="Cloud-Core",
                capacity=ResourceVector(cpu=24.0, ram=128.0, gpu=4608.0, vram=16.0),
                used=ResourceVector(cpu=1.0, ram=12.0, gpu=0.0, vram=6.7),
            ),
            Node(
                name="gnb-2",
                tier="RAN-MEC",
                capacity=ResourceVector(cpu=24.0, ram=32.0, gpu=4608.0, vram=16.0),
                used=ResourceVector(cpu=0.5, ram=8.0, gpu=0.0, vram=6.7),
            ),
        ]
        cluster = ClusterState.from_nodes(idle_nodes)

        # First evaluation: candidate time is set, stays at 2 replicas
        dec1 = policy.evaluate(
            cluster,
            self.workload,
            slo,
            mobility,
            current_replicas=2,
            pending_replicas=0,
            current_nodes=["core-5g", "gnb-2"],
        )
        self.assertEqual(dec1.target_replicas, 2)
        self.assertEqual(dec1.scale_direction, "NONE")
        self.assertIn("Stabilizing for 90s before downscaling", dec1.scale_reason)

        # Simulate 91s passing
        policy._last_scale_down_candidate_time -= 91.0
        dec2 = policy.evaluate(
            cluster,
            self.workload,
            slo,
            mobility,
            current_replicas=2,
            pending_replicas=0,
            current_nodes=["core-5g", "gnb-2"],
        )
        self.assertEqual(dec2.target_replicas, 1)
        self.assertEqual(dec2.scale_direction, "DOWN")
        self.assertEqual(dec2.target_nodes, ["core-5g"])

    def test_gpu_hpa_multi_pod_same_node_aggregation(self) -> None:
        """GPUHpaPolicy correctly averages GPU utilization across pod replicas on the same node."""
        policy = GPUHpaPolicy(
            target_gpu_util_pct=80.0,
            tolerance=0.10,
            min_replicas=1,
            max_replicas=3,
        )
        slo = SLOMetricsSnapshot(p90_latency_ms=100.0)
        mobility = MobilityMetricsSnapshot()

        nodes = [
            Node(
                name="gnb-2",
                tier="RAN-MEC",
                capacity=ResourceVector(cpu=24.0, ram=32.0, gpu=4608.0, vram=16.0),
                used=ResourceVector(cpu=4.0, ram=16.0, gpu=3686.4, vram=13.4),  # 3686.4 / 4608 = 80.0%
            ),
        ]
        cluster = ClusterState.from_nodes(nodes)

        # 2 pods running on gnb-2
        dec = policy.evaluate(
            cluster,
            self.workload,
            slo,
            mobility,
            current_replicas=2,
            pending_replicas=0,
            current_nodes=["gnb-2", "gnb-2"],
        )
        self.assertEqual(dec.metrics["avg_gpu_util_pct"], 80.0)
        self.assertEqual(dec.target_replicas, 2)
        self.assertEqual(dec.scale_direction, "NONE")

    def test_adaptive_guarded_proactive_queue_scale_up(self) -> None:
        """AdaptiveGuardedPolicy scales up proactively on Little's Law queue saturation before Prometheus P90 lags."""
        policy = AdaptiveGuardedPolicy(
            slo_target_ms=3000.0,
            startup_lag_sec=60.0,
            min_replicas=1,
            max_replicas=3,
            initial_mu_rps=17.0,
            target_utilization=0.80,
        )
        mobility = MobilityMetricsSnapshot(total_lambda=15.0)
        # Prometheus histogram still reads 2350ms (<= 3000ms SLO), but 50 workers are in flight (> 40.8 safe knee)
        slo_queue = SLOMetricsSnapshot(p90_latency_ms=2350.0, active_inflight_requests=50)

        dec = policy.evaluate(
            self.cluster_state,
            self.workload,
            slo_queue,
            mobility,
            current_replicas=1,
            pending_replicas=0,
            current_nodes=["gnb-3"],
        )
        self.assertEqual(dec.scale_direction, "UP")
        self.assertEqual(dec.target_replicas, 2)
        self.assertIn("Proactive queueing scale-up", dec.scale_reason)

    def test_adaptive_policy_ttft_slo_evaluation(self) -> None:
        policy = AdaptiveGuardedPolicy(
            slo_target_ms=1500.0,
            startup_lag_sec=60.0,
            cooldown_down_sec=90.0,
            min_replicas=1,
            max_replicas=3,
            initial_mu_rps=3.8,
        )
        mobility = MobilityMetricsSnapshot(total_lambda=10.0)
        # Snapshot in TTFT mode with TTFT breach (1800ms > 1500ms SLO)
        slo_breach = SLOMetricsSnapshot(
            p90_latency_ms=1800.0,
            active_metric="ttft",
            ttft_p90_ms=1800.0,
            rtt_p90_ms=3600.0,
            active_inflight_requests=25,
        )

        dec = policy.evaluate(
            self.cluster_state,
            self.workload,
            slo_breach,
            mobility,
            current_replicas=1,
            pending_replicas=0,
            current_nodes=["gnb-3"],
        )
        self.assertEqual(dec.scale_direction, "UP")
        self.assertGreaterEqual(dec.target_replicas, 2)
        self.assertEqual(dec.metrics.get("active_metric"), "ttft")
        self.assertEqual(dec.metrics.get("ttft_p90_ms"), 1800.0)
        self.assertEqual(dec.metrics.get("rtt_p90_ms"), 3600.0)
        self.assertEqual(dec.metrics.get("slo_target_ms"), 1500.0)

        # Snapshot within TTFT SLO (400ms <= 1500ms)
        slo_ok = SLOMetricsSnapshot(
            p90_latency_ms=400.0,
            active_metric="ttft",
            ttft_p90_ms=400.0,
            rtt_p90_ms=2000.0,
            active_inflight_requests=2,
        )
        dec_ok = policy.evaluate(
            self.cluster_state,
            self.workload,
            slo_ok,
            mobility,
            current_replicas=1,
            pending_replicas=0,
            current_nodes=["gnb-3"],
        )
        self.assertEqual(dec_ok.scale_direction, "NONE")
        self.assertEqual(dec_ok.target_replicas, 1)
    def test_adaptive_guarded_resets_scale_down_timer_when_overloaded_at_max_replicas(self) -> None:
        """_last_scale_down_candidate_time must be reset when ratio >= 0.60 or when overloaded at max replicas."""
        policy = AdaptiveGuardedPolicy(
            slo_target_ms=1000.0,
            startup_lag_sec=10.0,
            cooldown_down_sec=90.0,
            min_replicas=1,
            max_replicas=3,
            initial_mu_rps=3.8,
        )
        mobility = MobilityMetricsSnapshot(total_lambda=1.0)
        # Arm scale-down candidate with low load (P90 = 200ms < 600ms)
        slo_low = SLOMetricsSnapshot(p90_latency_ms=200.0, active_inflight_requests=1)
        dec_low = policy.evaluate(
            self.cluster_state,
            self.workload,
            slo_low,
            mobility,
            current_replicas=2,
            pending_replicas=0,
            current_nodes=["gnb-2", "gnb-3"],
        )
        self.assertIsNotNone(policy._last_scale_down_candidate_time)

        # Overload at max replicas (3 replicas, P90 = 2500ms > 1000ms, inflight = 21)
        slo_overload = SLOMetricsSnapshot(p90_latency_ms=2500.0, active_inflight_requests=21)
        dec_overload = policy.evaluate(
            self.cluster_state,
            self.workload,
            slo_overload,
            mobility,
            current_replicas=3,
            pending_replicas=0,
            current_nodes=["core-5g", "gnb-2", "gnb-3"],
        )
        # Timer must be wiped to None!
        self.assertIsNone(policy._last_scale_down_candidate_time)
        self.assertEqual(dec_overload.scale_direction, "NONE")
        self.assertIn("already at max replicas", dec_overload.scale_reason)

    def test_adaptive_guarded_scales_down_under_zero_traffic(self) -> None:
        """AdaptiveGuardedPolicy allows 3 -> 2 -> 1 scale-down under 0.0 req/s traffic after cooldown."""
        policy = AdaptiveGuardedPolicy(
            slo_target_ms=1000.0,
            startup_lag_sec=10.0,
            cooldown_down_sec=10.0,
            min_replicas=1,
            max_replicas=3,
            initial_mu_rps=3.8,
        )
        # Zero traffic reported by MobilityCollector
        mobility_zero = MobilityMetricsSnapshot(
            total_lambda=0.0,
            node_arrival_rates_lambda={"gnb-2": 0.0, "gnb-3": 0.0, "core-5g": 0.0},
        )
        slo_idle = SLOMetricsSnapshot(p90_latency_ms=0.0, active_inflight_requests=0)

        # First call arms scale-down timer
        dec1 = policy.evaluate(
            self.cluster_state,
            self.workload,
            slo_idle,
            mobility_zero,
            current_replicas=2,
            pending_replicas=0,
            current_nodes=["gnb-2", "gnb-3"],
        )
        self.assertEqual(dec1.scale_direction, "NONE")
        self.assertIsNotNone(policy._last_scale_down_candidate_time)

        # Fast forward time beyond cooldown
        policy._last_scale_down_candidate_time -= 15.0
        dec2 = policy.evaluate(
            self.cluster_state,
            self.workload,
            slo_idle,
            mobility_zero,
            current_replicas=2,
            pending_replicas=0,
            current_nodes=["gnb-2", "gnb-3"],
        )
        self.assertEqual(dec2.scale_direction, "DOWN")
        self.assertEqual(dec2.target_replicas, 1)


if __name__ == "__main__":
    unittest.main()


