"""Offline coverage for scoped network counter evidence."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import network_counter_collector as collector


class CounterCollectorTests(unittest.TestCase):
    def test_interface_resets_and_namespace_retransmit_scope(self):
        source = {"name": "host", "kind": "local", "namespace": "host netns", "interfaces": ["eth0"]}
        dev = lambda n: f"eth0: {n} 2 3 4 0 0 0 0 5 6 7 8 0 0 0 0\n"
        snmp = lambda n: f"Tcp: Other RetransSegs\nTcp: 0 {n}\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.jsonl"
            instance = collector.NetworkCounterCollector([source], path, {"phase": "ramp"})
            with patch.object(collector, "_read", side_effect=[dev(10), snmp(4), dev(3), snmp(2)]):
                instance.sample("phase_start")
                instance.sample("phase_drained")
            records = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(records[0]["continuity"], "unknown")
        self.assertEqual(records[2]["discontinuity_fields"], ["rx_bytes"])
        self.assertEqual(records[2]["counters"]["rx_bytes"], 3)
        self.assertTrue(records[3]["discontinuity"])
        self.assertEqual(records[3]["scope"], "network_namespace_tcp")
        self.assertIsNone(records[3]["interface_attribution"])
        self.assertNotIn("interface", records[3])
        self.assertEqual([issue["scope"] for issue in instance.issues],
                         ["interface", "network_namespace_tcp"])

    def test_missing_interface_and_unreadable_namespace_are_evidence(self):
        source = {"name": "upf", "kind": "local", "namespace": "upf", "interfaces": ["ogstun"]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.jsonl"
            instance = collector.NetworkCounterCollector([source], path, {})
            with patch.object(collector, "_read", side_effect=["", OSError("unavailable")]):
                instance.sample("phase_start")
            records = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(records[0]["error"], "interface_not_found")
        self.assertIn("unavailable", records[1]["error"])
        self.assertIsNone(records[1]["interface_attribution"])
        self.assertEqual([issue["error"] for issue in instance.issues],
                         ["interface_not_found", "OSError: unavailable"])

    def test_empty_sources_are_not_valid_evidence(self):
        instance = collector.NetworkCounterCollector([], Path("unused"), {})
        self.assertEqual(instance.issues, [{"error": "no network counter sources"}])

    def test_invalid_source_configuration_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps([{"name": "x", "namespace": "host", "kind": "ssh",
                                         "host": "-oBadOption", "interfaces": ["eth0"]}]))
            with self.assertRaises(ValueError):
                collector.load_sources(path)


if __name__ == "__main__":
    unittest.main()
