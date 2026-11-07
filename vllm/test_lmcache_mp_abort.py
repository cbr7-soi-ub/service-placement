"""GPU-free lifecycle regressions; run inside the patched serving image.

The tests construct connector state directly and use fake futures: no model,
LMCache server, or GPU transfer is started.
"""

from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("vllm")
pytest.importorskip("lmcache")

from vllm.v1.outputs import KVConnectorOutput

from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector
from lmcache.integration.vllm.lmcache_mp_metadata import (
    LMCacheMPConnectorMetadata,
    LMCacheMPRequestMetadata,
    LMCacheMPRequestState,
)
from lmcache.integration.vllm.vllm_multi_process_adapter import LMCacheMPWorkerAdapter


@pytest.fixture
def worker():
    adapter = LMCacheMPWorkerAdapter.__new__(LMCacheMPWorkerAdapter)
    adapter.dispatcher = None
    adapter._health_event = Event()
    adapter._health_event.set()
    adapter.store_futures = {}
    adapter.retrieve_futures = {}
    adapter.store_events = {}
    adapter.retrieve_events = {}
    adapter.error_block_ids = set()
    adapter._dropped_retrieves = set()
    adapter._aborted_retrieves = set()
    adapter.finished_stores = set()
    adapter.previously_finished = set()
    adapter._returned_finished = set()
    adapter.request_telemetry = MagicMock()
    adapter.model_name = "test-model"
    adapter.parallel_strategy = SimpleNamespace(kv_world_size=1, kv_worker_id=0)
    return adapter


def retrieve(worker, done):
    future = MagicMock()
    future.query.return_value = done
    future.result.return_value = True
    worker.retrieve_futures["req"] = (future, [7])
    return future


def scheduler(state):
    connector = LMCacheMPConnector.__new__(LMCacheMPConnector)
    tracker = MagicMock()
    tracker.state = state
    connector.request_trackers = {"req": tracker}
    connector._aborted_retrieve_req_ids = set()
    connector.scheduler_adapter = MagicMock()
    connector.scheduler_adapter.lmcache_tokens_per_chunk = 128
    connector._group_tokens_per_block = [16]
    connector.lazy_offload = False
    return connector, tracker


def test_retrieve_stays_loading_until_worker_reports_completion():
    connector, tracker = scheduler(LMCacheMPRequestState.WAITING_FOR_LOAD)
    metadata = LMCacheMPConnectorMetadata()
    with patch.object(LMCacheMPRequestMetadata, "GetRetrieveMetadata", return_value=MagicMock()):
        connector._process_retrieve_requests(metadata)
    assert tracker.state == LMCacheMPRequestState.LOADING
    connector.update_connector_output(KVConnectorOutput(finished_recving={"req"}))
    assert tracker.state == LMCacheMPRequestState.READY


def test_loading_request_does_not_enqueue_store():
    connector, _ = scheduler(LMCacheMPRequestState.LOADING)
    metadata = LMCacheMPConnectorMetadata()
    output = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="req")],
        num_scheduled_tokens={"req": 32},
        total_num_scheduled_tokens=0,
    )
    connector._process_new_requests(output, metadata)
    assert len(metadata) == 0


def test_loading_cached_request_does_not_enqueue_store():
    connector, _ = scheduler(LMCacheMPRequestState.LOADING)
    metadata = LMCacheMPConnectorMetadata()
    output = SimpleNamespace(
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["req"], new_block_ids=[[]], resumed_req_ids=set()
        ),
        num_scheduled_tokens={"req": 32},
        total_num_scheduled_tokens=0,
    )
    connector._process_cached_requests(output, metadata)
    assert len(metadata) == 0


def test_abort_marker_is_drained_into_metadata_and_consumed_without_new_retrieve():
    connector, _ = scheduler(LMCacheMPRequestState.LOADING)
    connector._aborted_retrieve_req_ids.add("req")
    with (
        patch("lmcache.integration.vllm.lmcache_mp_connector._has_preemption_reqs", return_value=False),
        patch.object(connector, "_process_retrieve_requests"),
        patch.object(connector, "_process_new_requests"),
        patch.object(connector, "_process_cached_requests"),
        patch.object(connector, "_report_block_allocation_deltas"),
    ):
        metadata = connector.build_connector_meta(SimpleNamespace())
    assert metadata.aborted_retrieve_req_ids == {"req"}
    assert not connector._aborted_retrieve_req_ids

    worker_connector = LMCacheMPConnector.__new__(LMCacheMPConnector)
    worker_connector._connector_metadata = metadata
    worker_connector.worker_adapter = MagicMock()
    worker_connector.lazy_offload = False
    worker_connector.start_load_kv(SimpleNamespace())
    worker_connector.worker_adapter.mark_aborted_retrieves.assert_called_once_with({"req"})
    worker_connector.worker_adapter.batched_submit_retrieve_requests.assert_not_called()


def test_lazy_abort_does_not_finish_nonexistent_store():
    connector, _ = scheduler(LMCacheMPRequestState.LOADING)
    connector.lazy_offload = True
    connector._pending_store = MagicMock()
    request = SimpleNamespace(request_id="req", kv_transfer_params=None)
    assert connector.request_finished(request, []) == (False, None)
    connector._pending_store.mark_req_finished.assert_not_called()
    assert not connector._aborted_retrieve_req_ids


def test_abort_while_loading_sends_one_scheduler_marker_and_no_store_obligation():
    connector, _ = scheduler(LMCacheMPRequestState.LOADING)
    request = SimpleNamespace(request_id="req", kv_transfer_params=None)
    assert connector.request_finished(request, []) == (False, None)
    assert connector._aborted_retrieve_req_ids == {"req"}
    assert "req" not in connector.request_trackers
    connector.scheduler_adapter.end_session.assert_called_once_with("req")


def test_completed_normal_request_still_waits_for_store():
    connector, _ = scheduler(LMCacheMPRequestState.READY)
    request = SimpleNamespace(request_id="req", kv_transfer_params=None)
    assert connector.request_finished(request, []) == (True, None)
    assert not connector._aborted_retrieve_req_ids


def test_aborted_pending_retrieve_and_repeated_finished_id(worker):
    future = retrieve(worker, done=False)
    assert worker.get_finished({"req"}) == (set(), set())
    assert worker.get_finished({"req"}) == (set(), set())
    future.query.return_value = True
    assert worker.get_finished({"req"}) == (set(), {"req"})
    assert worker.get_finished({"req"}) == (set(), set())


def test_abort_marker_survives_retrieve_completion_before_engine_finished(worker):
    retrieve(worker, done=True)
    assert worker.get_finished(set()) == (set(), {"req"})
    worker.mark_aborted_retrieves({"req"})
    assert worker.get_finished(set()) == (set(), set())
    assert worker.get_finished({"req"}) == (set(), set())
    assert worker.get_finished({"req"}) == (set(), set())
    assert not worker._aborted_retrieves


def test_abort_and_receive_in_same_poll_do_not_emit_store(worker):
    retrieve(worker, done=True)
    worker.mark_aborted_retrieves({"req"})
    assert worker.get_finished({"req"}) == (set(), {"req"})
    assert worker.get_finished({"req"}) == (set(), set())


def test_unhealthy_retrieve_does_not_emit_a_repeated_store(worker):
    retrieve(worker, done=False)
    worker._health_event.clear()
    assert worker.get_finished({"req"}) == (set(), {"req"})
    assert worker.error_block_ids == {7}
    worker._health_event.set()
    assert worker.get_finished({"req"}) == (set(), set())


def test_unrelated_finished_store_is_not_suppressed(worker):
    retrieve(worker, done=False)
    assert worker.get_finished({"req", "other"}) == ({"other"}, set())
    assert worker.get_finished({"other"}) == (set(), set())


def test_normal_store_completion_waits_for_future_and_is_reported_once(worker):
    future = MagicMock()
    future.query.return_value = False
    future.result.return_value = True
    worker.store_futures["store"] = future
    assert worker.get_finished({"store"}) == (set(), set())
    future.query.return_value = True
    assert worker.get_finished(set()) == ({"store"}, set())
    assert worker.get_finished({"store"}) == (set(), set())
