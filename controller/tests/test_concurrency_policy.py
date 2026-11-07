"""Behavioral contracts for the calibrated concurrency policy and its telemetry."""

import io
import unittest
from unittest.mock import patch

from engine.models import ClusterState, ResourceVector, Workload
from engine.policies import ConcurrencyPolicy
from telemetry.mobility_collector import MobilityMetricsSnapshot
from telemetry.slo_collector import SLOCollector, SLOMetricsSnapshot


class ConcurrencyPolicyTests(unittest.TestCase):
    def setUp(self):
        self.cluster = ClusterState.from_nodes([])
        self.workload = Workload(name="vllm-edge-inference", namespace="services", requests=ResourceVector())
        self.mobility = MobilityMetricsSnapshot()

    def evaluate(self, policy, demand, ready=1, pending=0, sampled=100.0, endpoints=None, latency=0):
        snapshot = SLOMetricsSnapshot(
            vllm_outstanding_requests=demand, vllm_demand_sampled_at=sampled,
            vllm_demand_ready_endpoints=ready if endpoints is None else endpoints,
            p90_latency_ms=latency, active_inflight_requests=9999,
        )
        return policy.evaluate(self.cluster, self.workload, snapshot, self.mobility, ready, pending)

    @patch("engine.policies.concurrency.time.monotonic", return_value=100.0)
    def test_formula_bounds_pending_and_latency_independence(self, clock):
        policy = ConcurrencyPolicy(5, cooldown_down_sec=0)
        for demand, ready, pending, expected, direction in [
            (0, 1, 0, 1, "NONE"), (5, 1, 0, 1, "NONE"),
            (6, 1, 0, 2, "UP"), (100, 1, 0, 3, "UP"),
            (6, 1, 1, 2, "NONE"), (11, 1, 1, 3, "UP"),
            (0, 1, 1, 2, "NONE"), (0, 3, 0, 1, "DOWN"),
        ]:
            with self.subTest(demand=demand, ready=ready, pending=pending):
                result = self.evaluate(policy, demand, ready, pending, latency=100000)
                self.assertEqual((result.target_replicas, result.scale_direction), (expected, direction))

    @patch("engine.policies.concurrency.time.monotonic", return_value=100.0)
    def test_missing_stale_incomplete_and_nonfinite_hold(self, clock):
        policy = ConcurrencyPolicy(5, cooldown_down_sec=0, max_sample_age_sec=10)
        for demand, sample, endpoints in [(None, 100, 2), (0, 89, 2), (0, 101, 2),
                                           (float("nan"), 100, 2), (0, 100, 1)]:
            with self.subTest(demand=demand, sample=sample, endpoints=endpoints):
                result = self.evaluate(policy, demand, ready=2, sampled=sample, endpoints=endpoints)
                self.assertEqual((result.target_replicas, result.scale_direction), (2, "NONE"))
                self.assertFalse(result.metrics["demand_valid"])

    @patch("engine.policies.concurrency.time.monotonic")
    def test_down_stabilization_resets_on_missing_or_changed_demand(self, clock):
        policy = ConcurrencyPolicy(5, cooldown_down_sec=10)
        clock.return_value = 100
        self.assertEqual(self.evaluate(policy, 0, 3).target_replicas, 3)
        clock.return_value = 105
        self.evaluate(policy, None, 3, sampled=105)
        clock.return_value = 110
        self.assertEqual(self.evaluate(policy, 0, 3, sampled=110).target_replicas, 3)
        clock.return_value = 120
        self.assertEqual(self.evaluate(policy, 0, 3, sampled=120).target_replicas, 1)

    def test_invalid_configuration(self):
        for value in (0, -1, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ConcurrencyPolicy(value)


class DemandCollectorTests(unittest.TestCase):
    def scrape(self, texts, verified=True):
        collector = SLOCollector(collect_vllm_demand=True)
        def discover():
            collector._demand_discovery_verified = verified
            return [(str(i), f"http://pod{i}/metrics") for i in range(len(texts))]
        def fetch(request, timeout):
            index = int(request.full_url.split("pod")[1].split("/")[0])
            value = texts[index]
            if isinstance(value, Exception):
                raise value
            return io.BytesIO(value.encode())
        with patch.object(collector, "_discover_ready_vllm_pod_endpoints", side_effect=discover), \
             patch("telemetry.slo_collector.urllib.request.urlopen", side_effect=fetch):
            return collector._scrape_vllm_direct_telemetry()

    def test_running_and_waiting_are_summed_for_all_ready_endpoints(self):
        result = self.scrape(["vllm:num_requests_running 3\nvllm:num_requests_waiting 2\n",
                              'vllm:num_requests_running{model="m"} 4\nvllm:num_requests_waiting{model="m"} 1\n'])
        self.assertEqual(result["demand"], 10)
        self.assertEqual(result["demand_ready_endpoints"], 2)

    def test_missing_unreachable_invalid_or_fallback_is_not_zero(self):
        good = "vllm:num_requests_running 0\nvllm:num_requests_waiting 0\n"
        for texts, verified in [([good, OSError("offline")], True),
                                (["vllm:num_requests_running 0\n"], True),
                                (["vllm:num_requests_running 0\nvllm:num_requests_waiting NaN\n"], True),
                                ([good], False)]:
            with self.subTest(texts=texts, verified=verified):
                self.assertIsNone(self.scrape(texts, verified)["demand"])
        self.assertEqual(self.scrape([good])["demand"], 0)
