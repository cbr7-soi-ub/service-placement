import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from network_gate import _clock, _ssh_command, collect_network_gate, phase_gate


class NetworkGateTests(unittest.TestCase):
    def test_clock_interval_does_not_assume_symmetric_latency(self):
        proc = MagicMock()
        proc.stdout.readline.side_effect = ["READY\n", "1300\n"]
        with patch("network_gate.time.monotonic_ns", side_effect=[0, 100]), \
             patch("network_gate.time.time_ns", side_effect=[1_000, 1_100]), \
             patch("network_gate.subprocess.Popen", return_value=proc), \
             patch("network_gate.select.select", return_value=([proc.stdout], [], [])):
            sample = _clock("example")
        self.assertEqual((sample["offset_lower_ns"], sample["offset_upper_ns"]), (200, 300))

    def test_local_clock_step_is_rejected(self):
        proc = MagicMock()
        proc.stdout.readline.side_effect = ["READY\n", "1300\n"]
        with patch("network_gate.time.monotonic_ns", side_effect=[0, 100]), \
             patch("network_gate.time.time_ns", side_effect=[1_000, 10_000_000]), \
             patch("network_gate.subprocess.Popen", return_value=proc), \
             patch("network_gate.select.select", return_value=([proc.stdout], [], [])):
            self.assertIn("error", _clock("example"))


    def test_root_ssh_probes_use_operator_account(self):
        with patch("network_gate.os.geteuid", return_value=0), \
             patch.dict("network_gate.os.environ", {"SUDO_USER": "yogarn"}):
            command = _ssh_command("member@core", "hostname")
        self.assertEqual(command[:5], ["sudo", "-n", "-u", "yogarn", "--"])
        self.assertEqual(command[5:], ["ssh", "-o", "BatchMode=yes", "-o",
                                       "ConnectTimeout=5", "member@core", "hostname"])

    def test_supported_inventory_and_clock_checks_pass_with_scope_limitations(self):
        clocks = [dict(offset_lower_ns=lower, offset_upper_ns=upper) for lower, upper in
                  [(10_000_000, 20_000_000), (-30_000_000, -20_000_000), (0, 1), (0, 1)]]
        success = {"returncode": 0, "stdout": "", "stderr": ""}
        with tempfile.TemporaryDirectory() as tmp, \
             patch("network_gate._clock", side_effect=clocks), \
             patch("network_gate._run", return_value=success):
            report = collect_network_gate(Path(tmp) / "gate.json", max_clock_bound_ms=100)
        self.assertTrue(report["ready"])
        self.assertEqual(report["blockers"], [])
        self.assertTrue(any("interface attribution" in note
                            for note in report["limitations"]))

    def test_fail_closed_pairwise_bounds_and_no_overwrite(self):
        clocks = [dict(offset_lower_ns=lower, offset_upper_ns=upper) for lower, upper in
                  [(10_000_000, 20_000_000), (-30_000_000, -20_000_000), (0, 1), (0, 1)]]
        success = {"returncode": 0, "stdout": "", "stderr": ""}
        with tempfile.TemporaryDirectory() as tmp, \
             patch("network_gate._clock", side_effect=clocks), \
             patch("network_gate._run", return_value=success):
            path = Path(tmp) / "gate.json"
            report = collect_network_gate(path, max_clock_bound_ms=40)
            self.assertFalse(report["ready"])
            self.assertEqual(report["worst_pairwise_offset_bound_ms"], 50)
            self.assertIn("clock pairwise offset bound exceeds limit", report["blockers"])
            self.assertEqual(json.loads(path.read_text()), report)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "existing.json"
            path.write_text("preserve")
            with patch("network_gate._clock", return_value=clocks[0]), \
                 patch("network_gate._run", return_value=success):
                with self.assertRaises(FileExistsError):
                    collect_network_gate(path, max_clock_bound_ms=100)
            self.assertEqual(path.read_text(), "preserve")

    def test_missing_clock_cannot_pass(self):
        success = {"returncode": 0, "stdout": "", "stderr": ""}
        with tempfile.TemporaryDirectory() as tmp, \
             patch("network_gate._clock", return_value={"error": "unreachable"}), \
             patch("network_gate._run", return_value=success):
            report = collect_network_gate(Path(tmp) / "gate.json", max_clock_bound_ms=100)
        self.assertIsNone(report["worst_pairwise_offset_bound_ms"])
        self.assertFalse(report["ready"])
        self.assertIn("clock read failed: nuc", report["blockers"])

    def test_phase_gate_requires_both_boundaries_and_counter_continuity(self):
        good = {"ready": True, "blockers": []}
        bad = {"ready": False, "blockers": ["missing interface attribution"]}
        self.assertTrue(phase_gate(good, good, [])["ready"])
        self.assertFalse(phase_gate(bad, good, [])["ready"])
        self.assertFalse(phase_gate(good, bad, [])["ready"])
        result = phase_gate(good, good, [{"error": "interface_not_found"}])
        self.assertFalse(result["ready"])
        self.assertEqual(result["blockers"]["counters"][0]["error"], "interface_not_found")
        self.assertFalse(phase_gate({"ready": True, "blockers": ["inconsistent"]}, good, [])["ready"])


if __name__ == "__main__":
    unittest.main()
