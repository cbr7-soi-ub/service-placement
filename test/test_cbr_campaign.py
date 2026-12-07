"""Unit tests for CBR campaign automation, parameterized mobility tc, and plotting."""
from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "test" / "scripts"
sys.path.insert(0, str(REPO_ROOT / "test"))
sys.path.insert(0, str(SCRIPTS_DIR))

import mobility_tc
import plot_cbr_campaign
import run_cbr_campaign
import unified_benchmark_runner as ubr


class CbrCampaignTests(unittest.TestCase):
    def test_mobility_tc_delay_ms_10_and_deleted_serving_pod_cleanup(self) -> None:
        target = {
            "namespace": "services",
            "pod": "vllm-test",
            "container": "vllm-serve",
            "node": "gnb-2",
        }
        calls: list[tuple[Any, ...]] = []

        def fake_tc(tgt, *args):
            calls.append(args)
            if args[:2] == ("-j", "qdisc"):
                return '[{"kind": "noqueue"}]'
            return ""

        with patch.object(mobility_tc, "tc", side_effect=fake_tc):
            mobility_tc.apply_shaping(target, [], delay_ms=10.0)

        netem_calls = [c for c in calls if "netem" in c]
        self.assertEqual(len(netem_calls), 1)
        self.assertIn("10ms", netem_calls[0])

        # Verify deleted ephemeral serving pod is skipped cleanly while UPF still runs
        with tempfile.TemporaryDirectory() as tmp:
            journal = Path(tmp) / "tc.json"
            journal.write_text(
                json.dumps({
                    "upfs": [{"namespace": "open5gs", "pod": "upf-gnb-2-0", "container": "upf", "uid": "u-1"}],
                    "serving": [{"namespace": "services", "pod": "vllm-deleted", "container": "vllm-serve", "uid": "s-1"}],
                }),
                encoding="utf-8",
            )

            def fake_remove(tgt):
                if tgt["pod"] == "vllm-deleted":
                    raise subprocess.CalledProcessError(
                        1, ["kubectl"], output="", stderr='Error from server (NotFound): pods "vllm-deleted" not found'
                    )

            with patch.object(sys, "argv", ["mobility_tc.py", "remove", "--journal", str(journal)]), \
                 patch.object(mobility_tc, "remove_shaping", side_effect=fake_remove):
                mobility_tc.main()
            self.assertFalse(journal.exists())

    def test_schedule_validation_and_controller_cmds(self) -> None:
        phases = run_cbr_campaign.parse_schedule(run_cbr_campaign.DEFAULT_SCHEDULE)
        self.assertEqual(len(phases), 7)
        self.assertEqual(max(p["total"] for p in phases), 24)
        self.assertEqual(phases[0]["split"], "3:1")
        self.assertEqual(phases[-1]["split"], "1:3")

        with self.assertRaises(ValueError):
            run_cbr_campaign.parse_schedule("10:6:5")

        ns = run_cbr_campaign.argparse.Namespace(
            slo_ms=1000.0,
            poll_interval=15.0,
            startup_lag=60.0,
            cooldown_down=60.0,
            max_replicas=3,
            prom_url="http://10.34.211.140:30991",
        )
        prop_cmd = run_cbr_campaign.build_controller_cmd(arm="proposed", args=ns, telemetry_path=Path("/tmp/p.jsonl"))
        base_cmd = run_cbr_campaign.build_controller_cmd(arm="baseline", args=ns, telemetry_path=Path("/tmp/b.jsonl"))
        self.assertIn("adaptive", prop_cmd)
        self.assertIn("--use-ttft", prop_cmd)
        self.assertIn("gpu_hpa", base_cmd)
        self.assertIn("--disable-lmcache", base_cmd)

    def test_send_streaming_request_uses_telemetry_session(self) -> None:
        class FakeContent:
            def __init__(self, lines: list[bytes]) -> None:
                self._lines = iter(lines)

            def __aiter__(self):
                return self

            async def __anext__(self) -> bytes:
                try:
                    return next(self._lines)
                except StopIteration as exc:
                    raise StopAsyncIteration from exc

        class FakeResp:
            status = 200
            headers = {}

            def __init__(self) -> None:
                self.content = FakeContent([
                    b'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":null}]}\n',
                    b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":1}}\n',
                    b"data: [DONE]\n",
                ])

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        bound_session = MagicMock()
        bound_session.post = MagicMock(return_value=FakeResp())
        oob_session = MagicMock()
        seen_sessions: list[Any] = []

        async def fake_post(sess, url, token, **kwargs):
            seen_sessions.append((sess, url, token, kwargs["ue_ip"]))

        async def _run():
            with patch.object(ubr, "_post_ue_observation", side_effect=fake_post):
                await ubr.send_streaming_request(
                    session=bound_session,
                    url="http://10.34.211.196:30090/v1/chat/completions",
                    payload={"model": "m", "messages": [], "stream": True},
                    req_id=1,
                    conv_id=1,
                    turn=1,
                    workload_ue=4,
                    phase="phase_01",
                    split_str="3:1",
                    mode="proposed",
                    target_gnb="gnb-2",
                    ue_ip="10.63.1.101",
                    telemetry_url="http://10.34.211.140:31670/observations",
                    telemetry_token="tok",
                    telemetry_session=oob_session,
                )
                await asyncio.sleep(0.05)

        asyncio.run(_run())
        self.assertEqual(len(seen_sessions), 1)
        self.assertIs(seen_sessions[0][0], oob_session)
        self.assertEqual(seen_sessions[0][3], "10.63.1.101")

    def test_plot_cbr_campaign_generates_all_charts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            phases = [
                (4, "3:1", 210.0, 120.0, 2.0, 0.0, {"gnb-2": 0, "gnb-3": 0, "core-5g": 1}, {"gnb-2": 1, "gnb-3": 0, "core-5g": 0}),
                (10, "8:2", 480.0, 185.0, 5.0, 0.0, {"gnb-2": 0, "gnb-3": 0, "core-5g": 1}, {"gnb-2": 1, "gnb-3": 0, "core-5g": 0}),
                (18, "15:3", 1250.0, 410.0, 22.0, 1.5, {"gnb-2": 1, "gnb-3": 0, "core-5g": 1}, {"gnb-2": 1, "gnb-3": 1, "core-5g": 0}),
                (24, "20:4", 1980.0, 690.0, 44.0, 4.0, {"gnb-2": 1, "gnb-3": 1, "core-5g": 1}, {"gnb-2": 1, "gnb-3": 1, "core-5g": 1}),
                (18, "6:12", 1420.0, 450.0, 28.0, 2.0, {"gnb-2": 1, "gnb-3": 1, "core-5g": 1}, {"gnb-2": 1, "gnb-3": 1, "core-5g": 0}),
                (10, "2:8", 610.0, 195.0, 7.0, 0.0, {"gnb-2": 0, "gnb-3": 1, "core-5g": 1}, {"gnb-2": 0, "gnb-3": 1, "core-5g": 0}),
                (4, "1:3", 260.0, 115.0, 3.0, 0.0, {"gnb-2": 0, "gnb-3": 0, "core-5g": 1}, {"gnb-2": 0, "gnb-3": 1, "core-5g": 0}),
            ]
            t0 = 1_700_000_000.0
            for arm_idx, arm in enumerate(("baseline", "proposed")):
                arm_dir = run_dir / arm
                arm_dir.mkdir()
                csv_rows = []
                phase_events = []
                pod_samples = []
                for idx, (ues, split, b_p90, p_p90, b_viol, p_viol, b_nodes, p_nodes) in enumerate(phases):
                    s_ts = t0 + arm_idx * 1000 + idx * 60
                    e_ts = s_ts + 60
                    p90 = b_p90 if arm == "baseline" else p_p90
                    viol = b_viol if arm == "baseline" else p_viol
                    nodes = b_nodes if arm == "baseline" else p_nodes
                    csv_rows.append({
                        "phase": f"phase_{idx+1:02d}",
                        "workload_ue": ues,
                        "split_str": split,
                        "ttft_p50_ms": round(p90 * 0.6, 1),
                        "ttft_p90_ms": p90,
                        "ttft_slo_violations": int(round(viol)),
                        "ttft_slo_violation_pct": viol,
                        "ttft_slo_threshold_ms": 1000.0,
                        "success_requests": 100,
                        "failed_requests": 0,
                        "measurement_start_time": s_ts,
                        "measurement_end_time": e_ts,
                    })
                    phase_events.append({"event": "phase_started", "timestamp": s_ts, "phase": f"phase_{idx+1:02d}"})
                    phase_events.append({"event": "phase_drained", "timestamp": e_ts, "generation_end_time": e_ts, "phase": f"phase_{idx+1:02d}"})
                    for offset in (10, 30, 50):
                        pod_samples.append({"timestamp": s_ts + offset, "nodes": nodes})

                with (arm_dir / "unified_benchmark_summary.csv").open("w", newline="", encoding="utf-8") as fh:
                    writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(csv_rows)
                (arm_dir / f"phases_{arm}_1.jsonl").write_text(
                    "\n".join(json.dumps(e) for e in phase_events) + "\n", encoding="utf-8"
                )
                (arm_dir / "pod_distribution.jsonl").write_text(
                    "\n".join(json.dumps(p) for p in pod_samples) + "\n", encoding="utf-8"
                )

            out_dir = plot_cbr_campaign.generate_plots(
                baseline_dir=run_dir / "baseline",
                proposed_dir=run_dir / "proposed",
                out_dir=run_dir / "plots",
            )
            for stem in (
                "01_ttft_p90_comparison",
                "02_slo_violation_comparison",
                "03_pods_distribution_comparison",
                "04_campaign_summary_dashboard",
            ):
                self.assertTrue((out_dir / f"{stem}.png").stat().st_size > 1000)
                self.assertTrue((out_dir / f"{stem}.svg").stat().st_size > 1000)
            metrics = json.loads((out_dir / "summary_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(len(metrics["phases"]), 7)
            self.assertLess(metrics["overall"]["proposed_ttft_slo_violation_pct"], metrics["overall"]["baseline_ttft_slo_violation_pct"])
            self.assertTrue((out_dir / "summary_table.md").exists())


if __name__ == "__main__":
    unittest.main()
