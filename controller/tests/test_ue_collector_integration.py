"""Unit tests for UE Collector integration across SLOCollector, MobilityCollector, and ue-collector."""

from __future__ import annotations

from collections import Counter
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

from config.settings import ControllerSettings
from telemetry.mobility_collector import MobilityCollector
from telemetry.slo_collector import SLOCollector


def _load_ue_collector_modules():
    """Load telemetry/ue-collector as package 'collector' matching Dockerfile layout."""
    ue_dir = Path(__file__).resolve().parents[2] / "telemetry" / "ue-collector"
    if "collector" not in sys.modules:
        pkg = types.ModuleType("collector")
        pkg.__path__ = [str(ue_dir)]
        sys.modules["collector"] = pkg

    loaded = {}
    for mod_name in ("config", "buckets", "sessions", "metrics", "server"):
        full_name = f"collector.{mod_name}"
        if full_name in sys.modules:
            loaded[mod_name] = sys.modules[full_name]
            continue
        spec = importlib.util.spec_from_file_location(full_name, ue_dir / f"{mod_name}.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = mod
        spec.loader.exec_module(mod)
        loaded[mod_name] = mod
    return loaded


class UECollectorIntegrationTests(unittest.TestCase):
    def test_controller_settings_defaults_for_e2e_ttft(self) -> None:
        cfg = ControllerSettings()
        self.assertEqual(cfg.metric_mode, "ttft")
        self.assertEqual(cfg.poll_interval_seconds, 15.0)

    def test_slo_collector_prefers_ue_collector_e2e_ttft_and_keeps_vllm_inflight(self) -> None:
        collector = SLOCollector(metric_mode="ttft")

        def fake_query(query: str):
            if "ue_request_attempt_duration_p90_seconds" in query:
                return [{"metric": {"job": "ue-telemetry"}, "value": [0, "0.845"]}]
            return []

        with patch.object(collector, "_query_prometheus", side_effect=fake_query), \
             patch.object(collector, "_scrape_vllm_direct_telemetry", return_value={
                 "p90": 2100.0,
                 "p50": 1500.0,
                 "mean": 1400.0,
                 "ttft_p90": 180.0,
                 "ttft_p50": 90.0,
                 "ttft_mean": 85.0,
                 "inflight": 9,
                 "node_active": {"gnb-2": 9},
                 "node_p90": {"gnb-2": 2100.0},
                 "node_ttft_p90": {"gnb-2": 180.0},
             }):
            snap = collector.collect()

        self.assertEqual(snap.active_metric, "ttft")
        # Uses UE Collector's E2E TTFT p90 (0.845s -> 845.0ms), not vLLM server-side 180ms
        self.assertAlmostEqual(snap.p90_latency_ms, 845.0, places=3)
        self.assertAlmostEqual(snap.ttft_p90_ms, 845.0, places=3)
        # Retains vLLM direct active inflight for Little's Law queueing guard
        self.assertEqual(snap.active_inflight_requests, 9)
        self.assertEqual(snap.node_active_inflight, {"gnb-2": 9})

    def test_mobility_collector_reads_ue_upf_counts_and_falls_back_when_empty(self) -> None:
        collector = MobilityCollector()

        def fake_upf_query(query: str):
            if "ue_request_upf_placement_window_attempts" in query:
                return [
                    {"metric": {"node": "gnb-2"}, "value": [0, "45"]},
                    {"metric": {"node": "gnb-3"}, "value": [0, "15"]},
                    {"metric": {"node": "core-5g"}, "value": [0, "0"]},
                ]
            return []

        with patch.object(collector, "_query_prometheus", side_effect=fake_upf_query):
            snap = collector.collect()

        self.assertAlmostEqual(snap.traffic_shares["gnb-2"], 0.75, places=4)
        self.assertAlmostEqual(snap.traffic_shares["gnb-3"], 0.25, places=4)
        self.assertAlmostEqual(snap.node_arrival_rates_lambda["gnb-2"], 3.0, places=4)
        self.assertAlmostEqual(snap.node_arrival_rates_lambda["gnb-3"], 1.0, places=4)
        self.assertAlmostEqual(snap.total_lambda, 4.0, places=4)

        # Fallback to Envoy gnb:request_rate:lambda when UE Collector counts are all 0
        def fake_envoy_fallback(query: str):
            if "ue_request_upf_placement_window_attempts" in query:
                return [{"metric": {"node": "gnb-2"}, "value": [0, "0"]}]
            if query == "gnb:request_rate:lambda":
                return [
                    {"metric": {"gnb": "gnb-2"}, "value": [0, "2.0"]},
                    {"metric": {"gnb": "gnb-3"}, "value": [0, "6.0"]},
                ]
            return []

        with patch.object(collector, "_query_prometheus", side_effect=fake_envoy_fallback):
            fb = collector.collect()

        self.assertAlmostEqual(fb.traffic_shares["gnb-2"], 0.25, places=4)
        self.assertAlmostEqual(fb.traffic_shares["gnb-3"], 0.75, places=4)

    def test_ue_collector_15s_config_and_metrics_rendering(self) -> None:
        mods = _load_ue_collector_modules()
        config_mod = mods["config"]
        server_mod = mods["server"]
        metrics_mod = mods["metrics"]

        cfg_path = Path(__file__).resolve().parents[2] / "telemetry" / "ue-collector" / "config.yaml"
        settings = config_mod.load_settings(str(cfg_path))
        self.assertEqual(settings["window_seconds"], 15)
        self.assertEqual(settings["placement_window_seconds"], 15)

        parsed = server_mod._parse_observation({
            "ue_ip": "10.63.1.101",
            "duration_ms": 420.5,
            "http_status": 200,
            "success": True,
            "timed_out": False,
            "traffic_class": "user",
        })
        self.assertEqual(parsed[0], "user")
        self.assertEqual(parsed[1], "10.63.1.101")
        self.assertAlmostEqual(parsed[2], 0.4205, places=6)
        self.assertTrue(parsed[3])

        placement_text = metrics_mod.render_placement_metrics(
            [("gnb-2", "gnb-2"), ("gnb-2", "gnb-2"), ("gnb-3", "gnb-3")],
            settings,
        )
        self.assertIn('ue_request_upf_placement_window_attempts{node="gnb-2"} 2', placement_text)
        self.assertIn('ue_request_upf_placement_window_attempts{node="gnb-3"} 1', placement_text)

        samples = [
            (10.0, 0.40, True, "gnb-2", "gnb-2", "gnb-2", "local", "gnb-2", False, 100.0, 1),
            (11.0, 1.20, False, "gnb-3", "gnb-3", "gnb-3", "local", "gnb-3", True, 101.0, 2),
        ]
        offload_snap = mods["buckets"].build_offload_snapshot([], [], 12.0, 102.0, settings)
        metrics_text = metrics_mod.render_metrics(
            samples,
            ingested=2,
            rejected=0,
            overflow=0,
            probe_ingested=0,
            mapping_time=11.0,
            session_counts=Counter({"gnb-2": 1, "gnb-3": 1}),
            now=12.0,
            settings=settings,
            offload_snap=offload_snap,
        )
        self.assertIn("ue_request_attempt_duration_p90_seconds 1.2", metrics_text)
        self.assertIn("ue_request_duration_p90_seconds 0.4", metrics_text)


if __name__ == "__main__":
    unittest.main()
