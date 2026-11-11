"""Offline regression coverage for benchmark stream validity and durable accounting."""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch


SPEC = importlib.util.spec_from_file_location(
    "unified_benchmark_runner", Path(__file__).with_name("unified_benchmark_runner.py")
)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)

REMOTE_SPEC = importlib.util.spec_from_file_location(
    "overnight_remote", Path(__file__).parent / "scripts" / "overnight_remote.py"
)
remote = importlib.util.module_from_spec(REMOTE_SPEC)
REMOTE_SPEC.loader.exec_module(remote)


class PhaseScheduleTests(unittest.TestCase):
    def test_exact_ramp_and_mobility_allocations_are_preserved_in_order(self):
        ramp = runner.parse_phase_schedule(
            "2:1:1,8:4:4,16:8:8,32:16:16,50:25:25,32:16:16,16:8:8,8:4:4,2:1:1"
        )
        mobility = runner.parse_phase_schedule(
            "16:14:2,16:12:4,16:10:6,16:8:8,16:6:10,16:4:12,16:2:14"
        )
        self.assertEqual([p["workload_ue"] for p in ramp], [2, 8, 16, 32, 50, 32, 16, 8, 2])
        self.assertEqual(
            [(p["gnb2_ues"], p["gnb3_ues"]) for p in mobility],
            [(14, 2), (12, 4), (10, 6), (8, 8), (6, 10), (4, 12), (2, 14)],
        )
        self.assertEqual([p["phase"] for p in mobility], [f"phase_{i:02d}" for i in range(1, 8)])

    def test_invalid_or_inconsistent_allocations_fail_closed(self):
        for schedule in ("", "16:14", "16:14:1", "0:0:0", "16:-1:17", "bad"):
            with self.subTest(schedule=schedule), self.assertRaises(ValueError):
                runner.parse_phase_schedule(schedule)

class WorkerTerminalTests(unittest.TestCase):
    def run_worker_case(self, returncode, polls, *, marker=None, signum=None,
                        deadline=1000, force_kill=False, missing_process=False):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            out = run / "condition"
            out.mkdir()
            if marker:
                if marker == "restore.request":
                    (run / marker).touch()
                elif marker == "stop.request":
                    ident = remote.process_identity(os.getpid())
                    (out / marker).write_text(json.dumps({"identity": ident}))
                else:
                    (out / marker).touch()
            args = argparse.Namespace(
                run=str(run), condition="condition", role="controller", repo=str(run),
                deadline=deadline, policy="adaptive", gpu_target=80, max_replicas=2,
                startup=60, initial_mu_rps=3.8, n_knee=7, n_safe=6,
            )
            child = Mock(pid=12345, returncode=None)
            observations = iter(polls)

            def poll():
                value = next(observations)
                if value is not None:
                    child.returncode = value
                return value

            def wait(timeout=None):
                if force_kill and timeout is not None:
                    raise subprocess.TimeoutExpired("controller", timeout)
                child.returncode = returncode
                return returncode

            def register(sig, handler):
                if signum == sig:
                    handler(sig, None)

            child.poll.side_effect = poll
            child.wait.side_effect = wait
            times = iter([100, 100, 100, 100])
            with patch.object(remote.subprocess, "Popen", return_value=child), \
                    patch.object(remote.signal, "signal", side_effect=register), \
                    patch.object(remote.time, "time", side_effect=lambda: next(times, 150)), \
                    patch.object(remote.time, "sleep"), \
                    patch.object(remote.os, "killpg") as kill:
                if missing_process:
                    kill.side_effect = ProcessLookupError
                remote.run_worker(args)
            return json.loads((out / "worker.json").read_text()), kill, child

    def test_crash_with_stale_stop_marker_is_not_success(self):
        for polls in ([1], [None, 1]):
            with self.subTest(polls=polls):
                state, kill, _ = self.run_worker_case(1, polls, marker="stop.request")
                self.assertEqual(state["state"], "failed")
                self.assertEqual(state["returncode"], 1)
                self.assertEqual(state["terminal_reason"], "natural_exit")
                self.assertIsNone(state["termination_signal"])
                kill.assert_not_called()

    def test_stop_marker_without_live_process_does_not_hide_crash(self):
        state, _, _ = self.run_worker_case(
            2, [None, None], marker="stop.request", missing_process=True
        )
        self.assertEqual(state["state"], "failed")
        self.assertEqual(state["returncode"], 2)
        self.assertEqual(state["terminal_reason"], "natural_exit")

    def test_intentional_stop_retains_raw_returncode(self):
        for returncode in (0, -signal.SIGTERM):
            with self.subTest(returncode=returncode):
                state, kill, child = self.run_worker_case(
                    returncode, [None, None], marker="stop.request"
                )
                self.assertEqual(state["state"], "completed")
                self.assertEqual(state["returncode"], returncode)
                self.assertEqual(state["terminal_reason"], "stop_request")
                self.assertEqual(state["termination_signal"], signal.SIGTERM)
                kill.assert_called_once_with(child.pid, signal.SIGTERM)

    def test_requested_stop_does_not_mask_unexpected_exit_code(self):
        state, _, _ = self.run_worker_case(1, [None, None], marker="stop.request")
        self.assertEqual(state["state"], "failed")
        self.assertEqual(state["returncode"], 1)
        self.assertEqual(state["terminal_reason"], "stop_request")

    def test_forced_intentional_stop_records_sigkill(self):
        state, kill, child = self.run_worker_case(
            -signal.SIGKILL, [None, None], marker="stop.request", force_kill=True
        )
        self.assertEqual(state["state"], "completed")
        self.assertEqual(state["returncode"], -signal.SIGKILL)
        self.assertEqual(state["terminal_reason"], "stop_request")
        self.assertEqual(state["termination_signal"], signal.SIGKILL)
        self.assertEqual(kill.call_args_list, [
            unittest.mock.call(child.pid, signal.SIGTERM),
            unittest.mock.call(child.pid, signal.SIGKILL),
        ])

    def test_deadline_signal_and_restoration_are_distinct_interruptions(self):
        for reason, kwargs in (
            ("deadline", {"deadline": 120}),
            ("signal", {"signum": signal.SIGINT}),
            ("restore_request", {"marker": "restore.request"}),
        ):
            with self.subTest(reason=reason):
                state, _, _ = self.run_worker_case(-signal.SIGTERM, [None, None], **kwargs)
                self.assertEqual(state["state"], "interrupted")
                self.assertEqual(state["terminal_reason"], reason)
                self.assertEqual(state["worker_signal"], kwargs.get("signum"))

    def test_natural_exit_and_unrequested_child_signal(self):
        for returncode, expected, reason in (
            (0, "completed", "natural_exit"),
            (1, "failed", "natural_exit"),
            (-signal.SIGTERM, "failed", "child_signal"),
        ):
            with self.subTest(returncode=returncode):
                # An expired deadline after the exit cannot explain its outcome.
                state, kill, _ = self.run_worker_case(returncode, [returncode], deadline=200)
                self.assertEqual(state["state"], expected)
                self.assertEqual(state["returncode"], returncode)
                self.assertEqual(state["terminal_reason"], reason)
                kill.assert_not_called()


class WorkerSubprocessSmokeTests(unittest.TestCase):
    """Exercise real local child exits and process-group termination in throwaway repos."""

    def test_local_worker_natural_crash_and_intentional_stop(self):
        real_popen = subprocess.Popen
        cases = (
            ("natural", "raise SystemExit(0)\n", False, "completed", 0, "natural_exit"),
            ("stale_stop_crash", "raise SystemExit(7)\n", True, "failed", 7, "natural_exit"),
            ("intentional_stop", "import time\ntime.sleep(10)\n", True,
             "completed", -signal.SIGTERM, "stop_request"),
        )
        for name, script, marker, expected, returncode, reason in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as directory:
                repo = Path(directory) / "repo"
                (repo / ".venv/bin").mkdir(parents=True)
                (repo / ".venv/bin/python3").symlink_to(sys.executable)
                (repo / "controller").mkdir()
                (repo / "controller/main.py").write_text(script)
                run = Path(directory) / "run"
                out = run / name
                out.mkdir(parents=True)
                if marker:
                    ident = remote.process_identity(os.getpid())
                    (out / "stop.request").write_text(json.dumps({"identity": ident}))
                args = argparse.Namespace(
                    run=str(run), condition=name, role="controller", repo=str(repo),
                    deadline=remote.time.time() + 30, policy="adaptive", gpu_target=80,
                    max_replicas=2, startup=60, initial_mu_rps=3.8, n_knee=7, n_safe=6,
                )
                children = []

                def launch(*argv, **kwargs):
                    child = real_popen(*argv, **kwargs)
                    children.append(child)
                    # Make the crash-before-marker-observation ordering deterministic.
                    if name != "intentional_stop":
                        child.wait(timeout=5)
                    return child

                try:
                    with patch.object(remote.subprocess, "Popen", side_effect=launch), \
                            patch.object(remote.signal, "signal"):
                        remote.run_worker(args)
                    state = json.loads((out / "worker.json").read_text())
                    self.assertEqual(state["state"], expected)
                    self.assertEqual(state["returncode"], returncode)
                    self.assertEqual(state["terminal_reason"], reason)
                    self.assertEqual(
                        state["termination_signal"],
                        signal.SIGTERM if name == "intentional_stop" else None,
                    )
                finally:
                    for child in children:
                        if child.poll() is None:
                            child.kill()
                        child.wait(timeout=5)


def event(data):
    return "data: " + json.dumps(data) + "\n\n"


def content(text="hello"):
    return event({"choices": [{"delta": {"content": text}, "finish_reason": None}]})


def finish(reason="stop"):
    return event({"choices": [{"delta": {}, "finish_reason": reason}]})


DONE = "data: [DONE]\n\n"
VALID = content() + finish() + DONE


class Response:
    def __init__(self, text=VALID, status=200, error=None):
        self.status = status
        self.headers = {}
        self.body = text
        self.error = error
        self.content = self.lines()

    async def lines(self):
        for line in self.body.splitlines(keepends=True):
            yield line.encode()
        if self.error is not None:
            raise self.error

    async def text(self):
        return self.body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


def session_for(response):
    return Mock(post=Mock(return_value=response))


async def send(response=None, **kwargs):
    return await runner.send_streaming_request(
        session=session_for(response or Response()), url="http://example/v1/chat/completions",
        payload={}, req_id=1, conv_id=1, turn=1, workload_ue=2, phase="test",
        split_str="50:50", mode="proposed", target_gnb="gnb-2", ue_ip="10.63.1.2",
        **kwargs,
    )


def stats(records, **kwargs):
    return runner.compute_phase_statistics(
        records, workload_ue=2, phase="test", split_str="50:50", mode="proposed", **kwargs
    )


def args_for(output_dir, *extra):
    with patch("sys.argv", ["runner", "--output-dir", str(output_dir), *extra]):
        return runner.parse_args()


class StreamingValidityTests(unittest.IsolatedAsyncioTestCase):
    async def test_continuous_usage_is_not_chunk_count_or_sum(self):
        body = content("several tokens in one chunk")
        body += event({"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 2}})
        body += content(" more") + finish("length")
        body += event({"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 9}}) + DONE
        rec, reply = await send(Response(body))
        self.assertTrue(rec.succeeded)
        self.assertEqual((rec.prompt_tokens, rec.completion_tokens, rec.tokens_produced), (12, 9, 9))
        self.assertEqual(rec.content_chunk_count, 2)
        self.assertEqual(rec.finish_reason, "length")
        self.assertIn("several tokens", reply)
        self.assertEqual(rec.to_dict()["itl_basis"], "content_chunk_gap_not_token_itl")
        self.assertEqual(rec.to_dict()["chunk_gap_mean_ms"], rec.to_dict()["itl_mean_ms"])


    async def test_request_id_is_preserved_in_header_and_trace(self):
        session = session_for(Response())
        record, _ = await runner.send_streaming_request(
            session=session, url="http://example/v1/chat/completions",
            payload={}, req_id=7, conv_id=1, turn=1, workload_ue=2, phase="test",
            split_str="50:50", mode="proposed", target_gnb="gnb-2", ue_ip="10.63.1.2",
        )
        request_id = session.post.call_args.kwargs["headers"]["X-Request-ID"]
        self.assertEqual(record.request_id, request_id)
        self.assertEqual(record.to_dict()["request_id"], request_id)

    async def test_missing_usage_is_unknown_not_estimated(self):
        rec, _ = await send()
        self.assertTrue(rec.succeeded)
        self.assertIsNone(rec.completion_tokens)
        self.assertEqual(rec.tokens_produced, 0)
        self.assertEqual(rec.token_count_basis, "unavailable")
        summary = stats([rec])
        self.assertEqual(summary["usage_missing_requests"], 1)
        self.assertEqual(summary["total_tokens"], 0)

    async def test_invalid_streams_keep_http_status_but_fail_all_metrics(self):
        cases = [
            (content() + finish(), "stream_truncated"),
            (content() + DONE, "stream_missing_or_invalid_finish"),
            (finish() + DONE, "stream_empty"),
            ("data: not-json\n\n" + VALID, "stream_invalid"),
            (event({"error": {"message": "engine failed"}}) + DONE, "stream_invalid"),
            (event({"choices": "bad"}) + DONE, "stream_invalid"),
            (event({"choices": [None]}) + DONE, "stream_invalid"),
            (content() + event({"usage": {"completion_tokens": -1}}) + finish() + DONE, "stream_invalid"),
        ]
        for body, failure in cases:
            with self.subTest(failure=failure, body=body):
                rec, _ = await send(Response(body))
                self.assertEqual(rec.http_status, 200)
                self.assertFalse(rec.succeeded)
                self.assertEqual(rec.failure_type, failure)
                self.assertTrue(rec.slo_violated)
                self.assertTrue(rec.ttft_slo_violated)
                summary = stats([rec], measurement_start_time=0, measurement_end_time=60)
                self.assertEqual(summary["success_requests"], 0)
                self.assertEqual(summary["gnb2_success"], 0)
                self.assertEqual(summary["all_attempt_joint_attainment_pct"], 0)
                self.assertEqual(summary["failed_stream_requests"], 1)
                self.assertEqual(summary["duration_s"], 60)

    async def test_timeout_after_headers_keeps_partial_content_and_status(self):
        rec, reply = await send(Response(content(), error=asyncio.TimeoutError()))
        self.assertEqual(rec.http_status, 200)
        self.assertEqual(rec.failure_type, "timeout")
        self.assertFalse(rec.succeeded)
        self.assertEqual(reply, "hello")
        self.assertEqual(stats([rec])["failed_timeout_requests"], 1)

    async def test_transport_failure_is_not_mislabeled_timeout(self):
        rec, _ = await send(Response(content(), error=runner.aiohttp.ClientConnectionError("reset")))
        self.assertEqual(rec.http_status, 200)
        self.assertEqual(rec.failure_type, "connection_error")
        self.assertEqual(stats([rec])["failed_timeout_requests"], 0)

    async def test_non_200_status_and_body_preserved(self):
        for status in (400, 429, 500, 503):
            rec, _ = await send(Response("backend unavailable", status=status))
            self.assertEqual(rec.http_status, status)
            self.assertFalse(rec.succeeded)
            self.assertIn("backend unavailable", rec.error_msg)

    async def test_rtt_includes_finish_and_done_wait(self):
        with patch.object(runner.time, "perf_counter", side_effect=[0, .1, .2, 1.5]):
            rec, _ = await send()
        self.assertEqual(rec.rtt_ms, 1500)
        self.assertEqual(rec.ttft_ms, 100)

    async def test_multiline_sse_data_and_comments(self):
        body = ': heartbeat\n\ndata: {"choices":\ndata: [{"delta":{"content":"ok"}}]}\n\n'
        rec, reply = await send(Response(body + finish() + DONE))
        self.assertTrue(rec.succeeded)
        self.assertEqual(reply, "ok")

    async def test_cancelled_request_is_persisted_before_cancellation_propagates(self):
        records = []
        with self.assertRaises(asyncio.CancelledError):
            await send(Response(content(), error=asyncio.CancelledError()), record_sink=records.append)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].failure_type, "cancelled")
        self.assertEqual(records[0].content_chunk_count, 1)
        self.assertFalse(records[0].succeeded)

    async def test_window_retains_outage_and_counts_all_attempts(self):
        good, _ = await send()
        good = good._replace(start_time=20, end_time=21, prompt_tokens=10, completion_tokens=8)
        bad = good._replace(req_id=2, start_time=1, end_time=2, stream_valid=False, failure_type="stream_truncated")
        summary = stats([good, bad], measurement_start_time=0, measurement_end_time=100)
        self.assertEqual(summary["duration_s"], 100)
        self.assertEqual(summary["rate_rps"], .01)
        self.assertEqual(summary["offered_rps"], .02)
        self.assertEqual(summary["admitted_rps"], .02)
        self.assertEqual(summary["rate_tok_per_sec"], .08)
        self.assertEqual(summary["all_attempt_joint_attainment_pct"], 50)
        self.assertEqual(summary["availability_pct"], 50)
        self.assertEqual(summary["gnb2_completed_rps"], .01)
        fallback = stats([good, bad])
        self.assertEqual(fallback["duration_s"], 20)
        self.assertEqual(fallback["measurement_window_basis"], "all_attempt_span_fallback")

    async def test_empty_outage_window_is_not_zero_duration(self):
        summary = stats([], measurement_start_time=100, measurement_end_time=160)
        self.assertEqual(summary["duration_s"], 60)
        self.assertEqual(summary["rate_rps"], 0)
        with self.assertRaises(ValueError):
            stats([], measurement_start_time=1)
        with self.assertRaises(ValueError):
            stats([], measurement_start_time=2, measurement_end_time=1)


class RecordingAndReadinessTests(unittest.IsolatedAsyncioTestCase):
    async def test_incremental_append_survives_phase_recreation_without_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "requests.jsonl"
            path.touch()
            first = runner.DurableRequestRecords(path)
            rec, _ = await send(record_sink=first.append)
            self.assertEqual(len(path.read_text().splitlines()), 1)
            second = runner.DurableRequestRecords(path)
            await send(Response(content(), error=asyncio.TimeoutError()), record_sink=second.append)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0], rec.to_dict())
            self.assertEqual(rows[1]["failure_type"], "timeout")
            self.assertEqual(len(first), 1)
            self.assertEqual(len(second), 1)

    async def test_flush_failure_propagates_without_retry_or_in_memory_success(self):
        records = runner.DurableRequestRecords(Path("not-used.jsonl"))
        stream = Mock()
        stream.flush.side_effect = OSError("disk failure")
        context = Mock()
        context.__enter__ = Mock(return_value=stream)
        context.__exit__ = Mock(return_value=False)
        with patch.object(Path, "open", return_value=context):
            with self.assertRaisesRegex(OSError, "disk failure"):
                await send(record_sink=records.append)
        self.assertEqual(stream.write.call_count, 1)
        self.assertEqual(stream.flush.call_count, 1)
        self.assertEqual(records, [])

    async def test_request_append_avoids_per_request_fsync(self):
        with tempfile.TemporaryDirectory() as tmp:
            records = runner.DurableRequestRecords(Path(tmp) / "requests.jsonl")
            with patch.object(runner.os, "fsync") as fsync:
                await send(record_sink=records.append)
            fsync.assert_not_called()
            self.assertEqual(len(records), 1)

    async def test_open_failure_does_not_turn_valid_request_into_silent_success(self):
        records = runner.DurableRequestRecords(Path("not-used.jsonl"))
        with patch.object(Path, "open", side_effect=PermissionError("read only")):
            with self.assertRaises(PermissionError):
                await send(record_sink=records.append)
        self.assertEqual(records, [])

    async def test_readiness_rejects_http200_without_valid_stream(self):
        rec, _ = await send(Response(content()))
        with patch.object(runner, "send_streaming_request", AsyncMock(return_value=(rec, "hello"))), \
             patch.object(runner, "time", Mock(time=Mock(side_effect=[0, 0, 0, 1, 2]))), \
             patch.object(runner.asyncio, "sleep", AsyncMock()):
            ready = await runner.wait_for_endpoints_ready([("test", "http://example")], "model", timeout_sec=1)
        self.assertFalse(ready)

    async def test_readiness_does_not_retry_recording_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(runner.aiohttp, "ClientSession", return_value=ResponseSession()), \
                 patch.object(Path, "open", side_effect=OSError("disk failure")):
                with self.assertRaisesRegex(OSError, "disk failure"):
                    await runner.wait_for_endpoints_ready(
                        [("test", "http://example")], "model", record_path=Path(tmp) / "requests.jsonl"
                    )

    async def test_dry_run_missing_telemetry_is_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = args_for(tmp)
            rec, _ = await send()
            with patch.object(runner, "query_prometheus_vector", return_value={}), \
                 patch.object(runner, "scrape_vllm_node_metrics", AsyncMock(return_value={})), \
                 patch.object(runner, "send_streaming_request", AsyncMock(return_value=(rec, "hello"))):
                self.assertFalse(await runner.execute_dry_run(args))

    async def test_suite_aborts_after_failed_dry_run_or_readiness(self):
        for dry_run in (True, False):
            with self.subTest(dry_run=dry_run), tempfile.TemporaryDirectory() as tmp:
                args = args_for(tmp, *( ["--dry-run"] if dry_run else [] ))
                with patch.object(runner, "execute_dry_run", AsyncMock(return_value=False)), \
                     patch.object(runner, "wait_for_endpoints_ready", AsyncMock(return_value=False)), \
                     patch.object(runner, "discover_tun_interfaces", return_value=([], [])), \
                     patch.object(runner, "run_ue_worker", AsyncMock()) as worker:
                    with self.assertRaisesRegex(RuntimeError, "failed"):
                        await runner.run_benchmark_suite(args)
                    worker.assert_not_called()

    async def test_unknown_tun_subnets_are_not_guessed_into_cells(self):
        interfaces = [{"ifname": "uesimtun0", "addr_info": [{"family": "inet", "local": "192.0.2.1"}]}]
        with patch.object(runner.subprocess, "check_output", return_value=json.dumps(interfaces).encode()):
            self.assertEqual(runner.discover_tun_interfaces(), ([], []))

    async def test_worker_payload_disables_thinking_and_records_once(self):
        stop = asyncio.Event()
        records = []
        session = session_for(Response())
        def record(rec):
            records.append(rec)
            stop.set()
        class Records(list):
            append = staticmethod(record)
        await runner.run_ue_worker(
            0, session, "http://example", 2, "test", "50:50", "proposed", "gnb-2",
            "10.63.1.2", stop, Records(), [0], [0], warmup_count=0,
        )
        self.assertEqual(session.post.call_args.kwargs["json"]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(len(records), 1)


class TelemetrySamplerTests(unittest.IsolatedAsyncioTestCase):
    def test_parse_vllm_pod_metrics_deduplicates_and_maps_nodes(self):
        raw = [
            {"metric": {"pod": "pod-1", "node": "gnb-2"}, "value": [100.0, "3.0"]},
            {"metric": {"pod": "pod-2", "node": "gnb-3"}, "value": [100.0, "5.0"]},
            {"metric": {"pod": "pod-3", "node": "core-5g"}, "value": [100.0, "2.0"]},
            {"metric": {"pod": "pod-1", "node": "gnb-2"}, "value": [100.0, "3.0"]},  # duplicate
        ]
        result = runner.parse_vllm_pod_metrics(raw)
        self.assertEqual(len(result), 3)
        self.assertEqual(result["pod-1"], {"node": "gnb-2", "value": 3.0})
        self.assertEqual(result["pod-2"], {"node": "gnb-3", "value": 5.0})
        self.assertEqual(result["pod-3"], {"node": "core-5g", "value": 2.0})

    def test_parse_vllm_pod_metrics_handles_none_or_malformed(self):
        self.assertEqual(runner.parse_vllm_pod_metrics(None), {})
        self.assertEqual(runner.parse_vllm_pod_metrics([]), {})
        raw = [{"metric": {"node": "gnb-2"}}, {"metric": {"pod": "p1"}, "value": ["bad"]}]
        self.assertEqual(runner.parse_vllm_pod_metrics(raw), {})

    async def test_telemetry_sampler_aggregates_prometheus_without_double_counting(self):
        prom_waiting = [
            {"metric": {"pod": "pod-1", "node": "gnb-2"}, "value": [100.0, "4.0"]},
            {"metric": {"pod": "pod-2", "node": "gnb-3"}, "value": [100.0, "6.0"]},
            {"metric": {"pod": "pod-3", "node": "core-5g"}, "value": [100.0, "1.0"]},
        ]
        prom_running = [
            {"metric": {"pod": "pod-1", "node": "gnb-2"}, "value": [100.0, "8.0"]},
            {"metric": {"pod": "pod-2", "node": "gnb-3"}, "value": [100.0, "8.0"]},
            {"metric": {"pod": "pod-3", "node": "core-5g"}, "value": [100.0, "4.0"]},
        ]
        prom_kv = [
            {"metric": {"pod": "pod-1", "node": "gnb-2"}, "value": [100.0, "0.45"]},
            {"metric": {"pod": "pod-2", "node": "gnb-3"}, "value": [100.0, "0.55"]},
            {"metric": {"pod": "pod-3", "node": "core-5g"}, "value": [100.0, "0.20"]},
        ]
        gpu_map = {"gnb-2": 85.0, "gnb-3": 90.0, "core-5g": 40.0}

        def fake_raw(prom_url, query):
            if "num_requests_waiting" in query:
                return prom_waiting
            if "num_requests_running" in query:
                return prom_running
            if "kv_cache_usage_perc" in query:
                return prom_kv
            return []

        sampler = runner.TelemetrySampler(
            prom_url="http://prometheus",
            gnb2_metrics_url="http://gnb2:30090/metrics",
            gnb3_metrics_url="http://gnb3:30090/metrics",
            interval_s=0.01,
        )

        with patch.object(runner, "query_prometheus_raw", side_effect=fake_raw), \
             patch.object(runner, "query_prometheus_vector", return_value=gpu_map):
            task = asyncio.create_task(sampler.start())
            await asyncio.sleep(0.05)
            sampler.stop()
            await task

        self.assertTrue(len(sampler.samples) > 0)
        first = sampler.samples[0]
        self.assertEqual(first["cluster_waiting"], 11.0)
        self.assertEqual(first["gnb2_waiting"], 4.0)
        self.assertEqual(first["gnb3_waiting"], 6.0)
        self.assertEqual(first["core5g_waiting"], 1.0)
        self.assertEqual(first["cluster_running"], 20.0)
        self.assertEqual(first["core5g_gpu_util"], 40.0)
        self.assertEqual(set(first["reporting_pods"]), {"pod-1", "pod-2", "pod-3"})

        summary = sampler.summarize()
        self.assertEqual(summary["cluster_queue_waiting_avg"], 11.0)
        self.assertEqual(summary["cluster_running_avg"], 20.0)
        self.assertEqual(summary["core5g_gpu_util_avg"], 40.0)

    async def test_telemetry_sampler_preserves_none_for_missing_node_pod(self):
        # Only gnb-3 has a pod; gnb-2 and core-5g have none
        prom_waiting = [
            {"metric": {"pod": "pod-gnb3", "node": "gnb-3"}, "value": [100.0, "0.0"]},
        ]
        sampler = runner.TelemetrySampler(
            prom_url="http://prometheus",
            gnb2_metrics_url=None,
            gnb3_metrics_url=None,
            interval_s=0.01,
        )
        with patch.object(runner, "query_prometheus_raw", return_value=prom_waiting), \
             patch.object(runner, "query_prometheus_vector", return_value={"gnb-3": 10.0}):
            task = asyncio.create_task(sampler.start())
            await asyncio.sleep(0.05)
            sampler.stop()
            await task

        sample = sampler.samples[0]
        self.assertEqual(sample["cluster_waiting"], 0.0)
        self.assertEqual(sample["gnb3_waiting"], 0.0)
        self.assertIsNone(sample["gnb2_waiting"])
        self.assertIsNone(sample["core5g_waiting"])

class ResponseSession:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def post(self, *args, **kwargs):
        return Response()


class ExitStatusTests(unittest.TestCase):
    def test_runtime_failure_exits_nonzero(self):
        with patch.object(runner, "parse_args", return_value=Mock()), \
             patch.object(runner, "run_benchmark_suite", AsyncMock(side_effect=RuntimeError("readiness failed"))):
            with self.assertRaises(SystemExit) as raised:
                runner.main()
        self.assertEqual(raised.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
