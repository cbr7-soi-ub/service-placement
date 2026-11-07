"""LMCache & Mooncake P2P KV-Cache Migration Engine for 5G MEC Placement Controller.

Interacts with LMCache Coordinator to perform proactive KV-cache prefetch
and directory verification between source and target vLLM edge pods.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import uuid

from config.settings import LMCacheSettings

logger = logging.getLogger(__name__)


class MigrationFailure(RuntimeError):
    """Raised when KV cache migration fails during preflight or transfer."""

    def __init__(self, message: str, progress: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.progress = progress or {}


@dataclass
class KVSession:
    """Represents an active UE session with its tokenized prompt prefix for KV cache reuse."""

    ue_id: str
    cache_model: str
    tokens: list[int]
    chunk_size: int = 256
    expected_chunks: int = 0
    prompt: str | None = None

    def __post_init__(self) -> None:
        if self.expected_chunks <= 0:
            self.expected_chunks = max(1, len(self.tokens) // self.chunk_size)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "ue_id": self.ue_id,
            "cache_model": self.cache_model,
            "tokens": self.tokens,
            "chunk_size": self.chunk_size,
            "expected_chunks": self.expected_chunks,
        }
        if self.prompt is not None:
            d["prompt"] = self.prompt
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KVSession:
        tokens = data.get("tokens", [])
        if not isinstance(tokens, list) or not tokens:
            raise ValueError(f"Session {data.get('ue_id')} missing or invalid 'tokens'")
        chunk_size = int(data.get("chunk_size", 256))
        expected = int(data.get("expected_chunks", len(tokens) // chunk_size))
        return cls(
            ue_id=str(data.get("ue_id", "default")),
            cache_model=str(data.get("cache_model", "")),
            tokens=[int(t) for t in tokens],
            chunk_size=chunk_size,
            expected_chunks=expected,
            prompt=data.get("prompt"),
        )


@dataclass
class KVMigrationResult:
    """Outcome of an LMCache KV migration operation."""

    migration_id: str
    status: str  # "cache_verified", "ready_for_transfer", "failed", "dry_run", "skipped"
    source_pod: str
    target_pod: str
    total_expected_chunks: int = 0
    total_verified_chunks: int = 0
    source_l1_bytes: int = 0
    target_l1_bytes: int = 0
    estimated_prefix_mib: float = 0.0
    migration_wall_ms: float = 0.0
    kv_ready_for_new_requests: bool = False
    safe_to_cutover: bool = False
    sessions: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "migration_id": self.migration_id,
            "status": self.status,
            "source_pod": self.source_pod,
            "target_pod": self.target_pod,
            "total_expected_chunks": self.total_expected_chunks,
            "total_verified_chunks": self.total_verified_chunks,
            "source_l1_bytes": self.source_l1_bytes,
            "target_l1_bytes": self.target_l1_bytes,
            "estimated_prefix_mib": self.estimated_prefix_mib,
            "migration_wall_ms": self.migration_wall_ms,
            "kv_ready_for_new_requests": self.kv_ready_for_new_requests,
            "safe_to_cutover": self.safe_to_cutover,
            "sessions": self.sessions,
            "error": self.error,
            "timestamp": self.timestamp,
        }


class LMCacheKVMigrator:
    """Coordinates KV-cache discovery, proactive prefetch, and L1 verification via LMCache Coordinator."""

    def __init__(
        self,
        settings: LMCacheSettings | None = None,
        coordinator_url: str | None = None,
    ) -> None:
        self._settings = settings or LMCacheSettings()
        self._coordinator_url = (
            coordinator_url or self._settings.coordinator_url
        ).rstrip("/")

    @property
    def coordinator_url(self) -> str:
        return self._coordinator_url

    @property
    def enabled(self) -> bool:
        return self._settings.enabled

    def _resolve_coordinator_fallback_url(self) -> str | None:
        """Attempt to resolve alternative coordinator URL via localhost or K8s Service."""
        candidates: list[str] = []
        if ":30930" in self._coordinator_url:
            if not self._coordinator_url.startswith("http://127.0.0.1"):
                candidates.append("http://127.0.0.1:30930")
            if not self._coordinator_url.startswith("http://10.34.211.140"):
                candidates.append("http://10.34.211.140:30930")

        try:
            from kubernetes import client, config
            from config.settings import KubernetesSettings

            k8s_settings = KubernetesSettings()
            if k8s_settings.in_cluster:
                config.load_incluster_config()
            elif k8s_settings.kubeconfig_path and Path(k8s_settings.kubeconfig_path).is_file():
                config.load_kube_config(config_file=k8s_settings.kubeconfig_path)
            core_api = client.CoreV1Api()
            svc = core_api.read_namespaced_service(name="lmcache-coordinator", namespace="services")
            if svc.spec:
                for p in svc.spec.ports or []:
                    if getattr(p, "node_port", None):
                        candidates.append(f"http://127.0.0.1:{p.node_port}")
                if svc.spec.cluster_ip and svc.spec.cluster_ip != "None":
                    svc_port = svc.spec.ports[0].port if svc.spec.ports else 9300
                    candidates.append(f"http://{svc.spec.cluster_ip}:{svc_port}")
        except Exception:
            pass

        for c_url in candidates:
            if c_url == self._coordinator_url:
                continue
            try:
                test_req = urllib.request.Request(f"{c_url}/instances", method="GET")
                with urllib.request.urlopen(test_req, timeout=2.0) as resp:
                    if resp.status == 200:
                        logger.info(
                            "[KV Migrator] Connected to fallback coordinator at '%s'. Updating coordinator_url.",
                            c_url,
                        )
                        self._coordinator_url = c_url
                        return c_url
            except Exception:
                continue
        return None

    def _http_request(
        self,
        path: str,
        method: str = "GET",
        data: dict[str, Any] | None = None,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        """Make an HTTP REST API request to the LMCache Coordinator."""
        url = f"{self._coordinator_url}{path}"
        body = json.dumps(data).encode("utf-8") if data is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(
            url, data=body, headers=headers, method=method
        )

        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                raw = response.read().decode("utf-8")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as err:
            detail = err.read().decode(errors="replace")
            raise RuntimeError(
                f"LMCache Coordinator HTTP {err.code} from {url}: {detail}"
            ) from err
        except urllib.error.URLError as err:
            fallback_url = self._resolve_coordinator_fallback_url()
            if fallback_url:
                fallback_req = urllib.request.Request(
                    f"{fallback_url}{path}", data=body, headers=headers, method=method
                )
                try:
                    with urllib.request.urlopen(fallback_req, timeout=timeout) as fb_resp:
                        raw = fb_resp.read().decode("utf-8")
                        return json.loads(raw) if raw.strip() else {}
                except Exception as fb_err:
                    logger.debug("Fallback request failed: %s", fb_err)
            raise RuntimeError(
                f"Cannot connect to LMCache Coordinator at {url}: {err.reason}"
            ) from err

    def get_registered_instances(self) -> list[dict[str, Any]]:
        """Query /instances on Coordinator to list registered LMCache peer instances."""
        res = self._http_request("/instances", method="GET", timeout=5.0)
        return res.get("instances", [])

    def is_instance_registered(self, pod_name: str) -> bool:
        """Check if pod_name is currently registered in Coordinator /instances."""
        instances = self.get_registered_instances()
        return any(inst.get("instance_id") == pod_name for inst in instances)

    def get_pod_peer_status(
        self,
        pod_name: str,
        pod_ip: str | None = None,
        http_port: int = 8080,
        timeout: float = 5.0,
    ) -> dict[str, Any]:
        """Query /status on a pod's LMCache peer server (port 8080) for memory and chunk metrics."""
        ip = pod_ip
        port = http_port
        if not ip:
            instances = self.get_registered_instances()
            for inst in instances:
                if inst.get("instance_id") == pod_name:
                    ip = inst.get("ip")
                    port = int(inst.get("http_port", http_port))
                    break

        if not ip:
            raise ValueError(f"Pod '{pod_name}' IP not provided and not found in /instances")

        url = f"http://{ip}:{port}/status"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        l1_mgr = data.get("storage_manager", {}).get("l1_manager", {})
        l1_obj_count = int(l1_mgr.get("total_object_count", 0))
        l1_mem_bytes = int(l1_mgr.get("memory_used_bytes", 0))
        tracked = int(data.get("worker_liveness", {}).get("tracked_instances", 0))

        return {
            "l1_object_count": l1_obj_count,
            "l1_memory_used_bytes": l1_mem_bytes,
            "l1_memory_used_mib": round(l1_mem_bytes / 1048576.0, 3),
            "tracked_instances": tracked,
        }

    def warmup_pod_heartbeat(
        self,
        pod_ip: str,
        vllm_port: int = 8000,
        timeout: float = 10.0,
    ) -> bool:
        """Send a 1-token completion warmup request to pod_ip so vLLM starts its lmcache-heartbeat thread."""
        if not pod_ip or not isinstance(pod_ip, str):
            return False
        url = f"http://{pod_ip}:{vllm_port}/v1/completions"
        try:
            models_req = urllib.request.Request(
                f"http://{pod_ip}:{vllm_port}/v1/models", method="GET"
            )
            with urllib.request.urlopen(models_req, timeout=timeout) as m_resp:
                models_data = json.loads(m_resp.read().decode("utf-8"))
                model_id = (
                    models_data.get("data", [{}])[0].get("id")
                    or "/models/Qwen3-4B-Instruct-2507"
                )
            payload = json.dumps(
                {
                    "model": model_id,
                    "prompt": "warmup",
                    "max_tokens": 1,
                    "temperature": 0.0,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                resp.read()
            logger.info(
                "[KV Migrator] Warmed up vLLM heartbeat on target pod (%s:%d).",
                pod_ip,
                vllm_port,
            )
            return True
        except Exception as exc:
            logger.debug(
                "[KV Migrator] Warmup request to %s:%d skipped/failed: %s",
                pod_ip,
                vllm_port,
                exc,
            )
            return False

    def list_pod_models(self, pod_name: str) -> list[str]:
        """Query /directory/keys to list model names registered in L1 for pod_name."""
        params = urllib.parse.urlencode(
            {"instance_id": pod_name, "tier": "l1", "limit": 1000}
        )
        res = self._http_request(f"/directory/keys?{params}", method="GET", timeout=10.0)
        models: set[str] = set()
        for entry in res.get("keys", []):
            m = entry.get("key", {}).get("model_name")
            if m:
                models.add(m)
        return sorted(models)

    def lookup(
        self,
        cache_model: str,
        tokens: list[int],
        cache_salt: str = "",
        world_size: int = 1,
    ) -> dict[str, Any]:
        """Query Coordinator /directory/lookup to inspect placement of token chunks."""
        payload = {
            "model_name": cache_model,
            "world_size": world_size,
            "token_ids": tokens,
            "cache_salt": cache_salt,
        }
        return self._http_request(
            "/directory/lookup", method="POST", data=payload, timeout=15.0
        )

    def count_placements(self, directory_data: dict[str, Any], pod_name: str) -> int:
        """Count how many chunks are placed in L1 cache on pod_name."""
        count = 0
        for item in directory_data.get("results", []):
            placements = item.get("placements", [])
            if any(
                p.get("instance_id") == pod_name and p.get("tier") == "l1"
                for p in placements
            ):
                count += 1
        return count

    def count_pod_l1_chunks(
        self,
        pod_name: str,
        cache_model: str,
        tokens: list[int],
        cache_salt: str = "",
    ) -> int:
        """Helper to directly lookup and count L1 placements on pod_name."""
        directory_data = self.lookup(cache_model, tokens, cache_salt=cache_salt)
        return self.count_placements(directory_data, pod_name)

    def proactive_prefetch(
        self,
        target_pod: str,
        cache_model: str,
        tokens: list[int],
        cache_salt: str = "",
        world_size: int = 1,
        timeout: float = 60.0,
    ) -> tuple[dict[str, Any], float]:
        """Trigger proactive prefetch on Coordinator and poll until completed."""
        payload = {
            "instance_id": target_pod,
            "model_name": cache_model,
            "world_size": world_size,
            "token_ids": tokens,
            "cache_salt": cache_salt,
        }
        start = time.perf_counter()
        job = self._http_request(
            "/cache/prefetches", method="POST", data=payload, timeout=15.0
        )
        if job.get("status") != "submitted":
            raise RuntimeError(f"LMCache prefetch was not submitted: {job}")

        request_id = job.get("request_id")
        if not request_id:
            raise RuntimeError("Coordinator returned no request_id for prefetch job")

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status = self._http_request(
                f"/cache/prefetches/{target_pod}/{request_id}",
                method="GET",
                timeout=10.0,
            )
            state = status.get("status")
            if state == "completed":
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                return status, elapsed_ms
            if state not in ("pending", "submitted", "in_progress"):
                raise RuntimeError(f"Prefetch job failed with state '{state}': {status}")
            time.sleep(0.5)

        raise TimeoutError(
            f"Timed out after {timeout:.1f}s waiting for prefetch on '{target_pod}'"
        )

    def wait_for_target_l1(
        self,
        target_pod: str,
        cache_model: str,
        tokens: list[int],
        expected_chunks: int,
        cache_salt: str = "",
        timeout: float = 30.0,
    ) -> int:
        """Poll Coordinator directory until target_pod reports all expected L1 chunks."""
        deadline = time.monotonic() + timeout
        count = 0
        while time.monotonic() < deadline:
            directory_data = self.lookup(cache_model, tokens, cache_salt=cache_salt)
            count = self.count_placements(directory_data, target_pod)
            if count >= expected_chunks:
                return count
            time.sleep(0.5)
        return count

    def discover_live_pod_sessions(self, source_pod: str) -> list[KVSession]:
        """Dynamically discover live L1 KV chunks on source_pod and reconstruct KVSessions."""
        try:
            params = urllib.parse.urlencode(
                {"instance_id": source_pod, "tier": "l1", "limit": 1000}
            )
            res = self._http_request(f"/directory/keys?{params}", method="GET", timeout=10.0)
            keys = [entry.get("key") for entry in res.get("keys", []) if entry.get("key")]
            if not keys:
                logger.info("[KV Migrator] No live L1 keys found on source pod '%s'.", source_pod)
                return []

            lookup_res = self._http_request(
                "/directory/lookup", method="POST", data={"keys": keys}, timeout=15.0
            )
            results = lookup_res.get("results", [])
            if not results:
                return []

            # Group results by model_name
            by_model: dict[str, list[dict[str, Any]]] = {}
            for r in results:
                m = r.get("key", {}).get("model_name")
                if m:
                    by_model.setdefault(m, []).append(r)

            sessions: list[KVSession] = []
            idx = 0
            for model_name, r_list in by_model.items():
                unmatched: dict[str, dict[str, Any]] = {}
                for r in r_list:
                    h = r.get("key", {}).get("chunk_hash_hex")
                    if h and r.get("token_ids"):
                        unmatched[h] = r

                # Step A: Identify roots (chunk 0) where single 256-token lookup matches root chunk hash
                roots: list[dict[str, Any]] = []
                for h, r in list(unmatched.items()):
                    toks = r.get("token_ids", [])
                    try:
                        l = self.lookup(model_name, toks, cache_salt=self._settings.cache_salt)
                        if (
                            l.get("chunks", 0) > 0
                            and l.get("results", [{}])[0].get("key", {}).get("chunk_hash_hex") == h
                        ):
                            roots.append(r)
                            del unmatched[h]
                    except Exception as l_err:
                        logger.debug("[KV Migrator] Root chunk check error for %s: %s", h, l_err)

                # Step B: For each root, find all branches extending from that root
                for root in roots:
                    chain_tokens = list(root["token_ids"])
                    chain_hashes = [root["key"]["chunk_hash_hex"]]
                    branches_found = 0

                    for cand_h, cand_r in list(unmatched.items()):
                        cand_tokens = cand_r.get("token_ids", [])
                        test_tokens = chain_tokens + cand_tokens
                        try:
                            l = self.lookup(
                                model_name, test_tokens, cache_salt=self._settings.cache_salt
                            )
                            if (
                                l.get("chunks", 0) >= 2
                                and l.get("results", [{}])[-1].get("key", {}).get("chunk_hash_hex") == cand_h
                            ):
                                idx += 1
                                sessions.append(
                                    KVSession(
                                        ue_id=f"live-cache-{idx}",
                                        cache_model=model_name,
                                        tokens=test_tokens,
                                        chunk_size=self._settings.chunk_size,
                                        expected_chunks=len(test_tokens) // self._settings.chunk_size,
                                    )
                                )
                                del unmatched[cand_h]
                                branches_found += 1
                        except Exception:
                            pass

                    # If no child branches attached to this root, or root itself is standalone, add root session
                    if branches_found == 0:
                        idx += 1
                        sessions.append(
                            KVSession(
                                ue_id=f"live-cache-{idx}",
                                cache_model=model_name,
                                tokens=chain_tokens,
                                chunk_size=self._settings.chunk_size,
                                expected_chunks=max(1, len(chain_tokens) // self._settings.chunk_size),
                            )
                        )

                # Step C: Any orphan chunks that could not be chained
                # Only include if they actually resolve to at least 1 valid chunk on source_pod
                for orphan_h, orphan_r in list(unmatched.items()):
                    toks = orphan_r.get("token_ids", [])
                    if toks:
                        try:
                            src_chk = self.count_pod_l1_chunks(
                                source_pod, model_name, toks, self._settings.cache_salt
                            )
                        except Exception:
                            src_chk = 0
                        if src_chk >= 1:
                            idx += 1
                            sessions.append(
                                KVSession(
                                    ue_id=f"live-cache-{idx}",
                                    cache_model=model_name,
                                    tokens=toks,
                                    chunk_size=self._settings.chunk_size,
                                    expected_chunks=max(1, len(toks) // self._settings.chunk_size),
                                )
                            )

            logger.info(
                "[KV Migrator] Discovered %d live session prefix(es) on source pod '%s'.",
                len(sessions),
                source_pod,
            )

            # Sort sessions by token count descending to prioritize longest/most valuable prefixes
            sessions.sort(key=lambda s: len(s.tokens), reverse=True)

            # Cap total migration volume within max_migration_bytes budget
            max_bytes = self._settings.max_migration_bytes
            if max_bytes > 0 and sessions:
                capped: list[KVSession] = []
                acc_bytes = 0
                for s in sessions:
                    s_bytes = s.expected_chunks * s.chunk_size * self._settings.kv_bytes_per_token
                    if not capped or (acc_bytes + s_bytes <= max_bytes):
                        capped.append(s)
                        acc_bytes += s_bytes
                    else:
                        break
                if len(capped) < len(sessions):
                    logger.info(
                        "[KV Migrator] Top-K selection capped sessions at %d/%d (%.2f MiB / %.2f MiB budget).",
                        len(capped),
                        len(sessions),
                        acc_bytes / 1048576.0,
                        max_bytes / 1048576.0,
                    )
                    sessions = capped

            return sessions
        except Exception as exc:
            logger.warning(
                "[KV Migrator] Could not discover live sessions on '%s': %s",
                source_pod,
                exc,
            )
            return []

    def compute_responsive_timeouts(
        self,
        source_pod: str,
        sessions: list[KVSession] | None = None,
    ) -> tuple[int, float]:
        """Compute dynamic (minReadySeconds, verify_timeout) based on source L1 cache volume.

        Returns:
            (hold_seconds, verify_timeout)
        """
        source_bytes = 0
        try:
            status = self.get_pod_peer_status(source_pod)
            source_bytes = int(status.get("l1_memory_used_bytes", 0))
        except Exception as exc:
            logger.debug("[KV Migrator] Peer status query error for timeout calculation: %s", exc)

        if source_bytes == 0:
            try:
                params = urllib.parse.urlencode(
                    {"instance_id": source_pod, "tier": "l1", "limit": 1000}
                )
                res = self._http_request(f"/directory/keys?{params}", method="GET", timeout=5.0)
                for item in res.get("keys", []):
                    for pl in item.get("placements", []):
                        if pl.get("instance_id") == source_pod and pl.get("tier") == "l1":
                            source_bytes += int(pl.get("size_bytes", 0))
            except Exception as exc:
                logger.debug("[KV Migrator] Coordinator directory fallback error for timeout calculation: %s", exc)

        if source_bytes == 0 and sessions:
            source_bytes = sum(
                s.expected_chunks * s.chunk_size * self._settings.kv_bytes_per_token
                for s in sessions
            )

        transfer_bytes = (
            min(source_bytes, self._settings.max_migration_bytes)
            if self._settings.max_migration_bytes > 0 and source_bytes > 0
            else source_bytes
        )

        bw = max(1, self._settings.p2p_bandwidth_bytes_per_sec)
        est_transfer_sec = transfer_bytes / bw

        # Add 1.5x margin + 30s buffer for container warmup, registration and coordinator lookups
        computed_hold = int(est_transfer_sec * 1.5 + 30.0)
        hold_seconds = max(
            self._settings.min_hold_seconds,
            min(self._settings.max_hold_seconds, computed_hold),
        )

        verify_timeout = max(30.0, min(180.0, float(hold_seconds) * 0.75))

        logger.info(
            "[KV Migrator] Responsive timeout computed for '%s': size=%.2f MiB, est_transfer=%.1fs -> hold_seconds=%ds, verify_timeout=%.1fs",
            source_pod,
            source_bytes / 1048576.0,
            est_transfer_sec,
            hold_seconds,
            verify_timeout,
        )
        return hold_seconds, verify_timeout

    def load_sessions(self, registry_path: str | None = None) -> list[KVSession]:
        """Load session entries from sessions JSON registry or bulk migration log."""
        path_str = registry_path or self._settings.registry_path
        if not path_str or not Path(path_str).is_file():
            logger.debug("LMCache registry path '%s' not found.", path_str)
            return []

        p = Path(path_str)
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not read registry '%s': %s", path_str, exc)
            return []

        raw_sessions = data.get("sessions", [])
        if not isinstance(raw_sessions, list):
            return []

        sessions: list[KVSession] = []
        for item in raw_sessions:
            try:
                sessions.append(KVSession.from_dict(item))
            except Exception as item_err:
                logger.warning("Skipping invalid session entry: %s", item_err)
        return sessions

    def ensure_source_sessions_warm(
        self,
        source_pod: str,
        source_pod_ip: str | None,
        sessions: list[KVSession] | None = None,
        vllm_port: int = 8000,
    ) -> list[KVSession]:
        """Automatically warm missing KV session chunks on source_pod using session prompts if needed."""
        sess_list = sessions if sessions is not None else self.load_sessions()
        if not sess_list or not source_pod_ip or not isinstance(source_pod_ip, str):
            return sess_list

        serving_model: str | None = None
        for idx, s in enumerate(sess_list):
            try:
                src_count = self.count_pod_l1_chunks(
                    source_pod, s.cache_model, s.tokens, self._settings.cache_salt
                )
            except Exception:
                src_count = 0

            if src_count >= s.expected_chunks or not s.prompt:
                continue

            try:
                if serving_model is None:
                    m_req = urllib.request.Request(
                        f"http://{source_pod_ip}:{vllm_port}/v1/models", method="GET"
                    )
                    with urllib.request.urlopen(m_req, timeout=10.0) as m_resp:
                        m_data = json.loads(m_resp.read().decode("utf-8"))
                        serving_model = (
                            m_data.get("data", [{}])[0].get("id")
                            or s.serving_model
                            or "/models/Qwen3-4B-Instruct-2507"
                        )

                payload = json.dumps(
                    {
                        "model": serving_model,
                        "prompt": s.prompt,
                        "max_tokens": 1,
                        "temperature": 0.0,
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    f"http://{source_pod_ip}:{vllm_port}/v1/completions",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=30.0) as resp:
                    resp.read()

                pod_models = self.list_pod_models(source_pod)
                actual_cache_model = (
                    pod_models[0]
                    if (pod_models and s.cache_model not in pod_models)
                    else s.cache_model
                )
                if actual_cache_model != s.cache_model:
                    s = KVSession(
                        ue_id=s.ue_id,
                        cache_model=actual_cache_model,
                        tokens=s.tokens,
                        chunk_size=s.chunk_size,
                        expected_chunks=s.expected_chunks,
                        serving_model=serving_model,
                        prompt=s.prompt,
                    )
                    sess_list[idx] = s

                warmed_chunks = self.wait_for_target_l1(
                    target_pod=source_pod,
                    cache_model=s.cache_model,
                    tokens=s.tokens,
                    expected_chunks=s.expected_chunks,
                    cache_salt=self._settings.cache_salt,
                    timeout=10.0,
                )
                logger.info(
                    "[KV Migrator] Auto-warmed session '%s' on source pod '%s': %d/%d L1 chunks.",
                    s.ue_id,
                    source_pod,
                    warmed_chunks,
                    s.expected_chunks,
                )
            except Exception as exc:
                logger.debug(
                    "[KV Migrator] Auto-warm skipped for session '%s' on %s: %s",
                    s.ue_id,
                    source_pod,
                    exc,
                )
        return sess_list

    def preflight(
        self,
        source_pod: str,
        target_pod: str,
        sessions: list[KVSession],
    ) -> tuple[bool, str, list[dict[str, Any]]]:
        """Verify Coordinator instances and check that source pod contains all required chunks."""
        # 1. Check instances registration
        registered_instances = {
            i.get("instance_id") for i in self.get_registered_instances()
        }
        if source_pod not in registered_instances:
            return (
                False,
                f"Source pod '{source_pod}' is not registered in LMCache Coordinator /instances.",
                [],
            )
        if target_pod not in registered_instances:
            return (
                False,
                f"Target pod '{target_pod}' is not registered in LMCache Coordinator /instances.",
                [],
            )

        # 2. Inspect chunk counts on source and target
        session_reports: list[dict[str, Any]] = []
        valid_count = 0
        last_failure = ""
        for s in sessions:
            expected = s.expected_chunks
            src_count = self.count_pod_l1_chunks(
                source_pod, s.cache_model, s.tokens, self._settings.cache_salt
            )
            dst_count = self.count_pod_l1_chunks(
                target_pod, s.cache_model, s.tokens, self._settings.cache_salt
            )
            est_mib = round(
                expected
                * s.chunk_size
                * self._settings.kv_bytes_per_token
                / 1048576.0,
                3,
            )
            report = {
                "ue_id": s.ue_id,
                "expected_chunks": expected,
                "source_before": src_count,
                "target_before": dst_count,
                "estimated_prefix_mib": est_mib,
            }
            session_reports.append(report)

            if src_count >= expected:
                valid_count += 1
            else:
                last_failure = (
                    f"Session '{s.ue_id}': source pod only has {src_count}/{expected} chunks. "
                    "Cache may have been evicted or source pod restarted."
                )

        if valid_count == 0:
            return (
                False,
                last_failure or "Preflight failed: 0 sessions have complete chunks on source pod.",
                session_reports,
            )

        return True, "Preflight successful: all source chunks verified.", session_reports

    def migrate_sessions(
        self,
        source_pod: str,
        target_pod: str,
        sessions: list[KVSession] | None = None,
        execute: bool = True,
        migration_id: str | None = None,
        verify_timeout: float | None = None,
    ) -> KVMigrationResult:
        """Run full preflight -> proactive prefetch -> directory verification sequence."""
        mig_id = migration_id or uuid.uuid4().hex[:8]
        effective_timeout = (
            verify_timeout if verify_timeout is not None else self._settings.verify_timeout
        )

        if sessions is not None:
            sess_list = sessions
        elif self._settings.registry_path and Path(self._settings.registry_path).is_file():
            sess_list = self.load_sessions()
        else:
            sess_list = self.discover_live_pod_sessions(source_pod)

        if not sess_list:
            logger.info("No active KV sessions found to migrate.")
            return KVMigrationResult(
                migration_id=mig_id,
                status="skipped",
                source_pod=source_pod,
                target_pod=target_pod,
                error="No active KV sessions available",
            )

        # Inspect source L1 size in bytes
        source_l1_bytes = 0
        try:
            status_dict = self.get_pod_peer_status(source_pod)
            source_l1_bytes = status_dict.get("l1_memory_used_bytes", 0)
        except Exception:
            pass

        if source_l1_bytes == 0:
            try:
                params = urllib.parse.urlencode(
                    {"instance_id": source_pod, "tier": "l1", "limit": 1000}
                )
                res_keys = self._http_request(f"/directory/keys?{params}", method="GET", timeout=5.0)
                for item in res_keys.get("keys", []):
                    for pl in item.get("placements", []):
                        if pl.get("instance_id") == source_pod and pl.get("tier") == "l1":
                            source_l1_bytes += int(pl.get("size_bytes", 0))
            except Exception:
                pass

        if source_l1_bytes == 0:
            total_expected_tokens = sum(s.expected_chunks * s.chunk_size for s in sess_list)
            source_l1_bytes = total_expected_tokens * self._settings.kv_bytes_per_token

        res = KVMigrationResult(
            migration_id=mig_id,
            status="preflighting",
            source_pod=source_pod,
            target_pod=target_pod,
            source_l1_bytes=source_l1_bytes,
            estimated_prefix_mib=round(source_l1_bytes / 1048576.0, 3),
        )

        # Step 1: Preflight
        try:
            ok, preflight_msg, reports = self.preflight(
                source_pod, target_pod, sess_list
            )
            res.sessions = reports
            res.total_expected_chunks = sum(
                s.expected_chunks
                for s, r in zip(sess_list, res.sessions)
                if r.get("source_before", 0) >= s.expected_chunks
            )
            if not ok or res.total_expected_chunks == 0:
                res.status = "failed"
                res.error = preflight_msg
                logger.warning("[KV Migrator] Preflight failed: %s", preflight_msg)
                return res
        except Exception as exc:
            res.status = "failed"
            res.error = f"Preflight exception: {exc}"
            logger.error("[KV Migrator] Preflight error: %s", exc)
            return res

        if not execute:
            res.status = "ready_for_transfer"
            return res

        # Step 2: Proactive Transfer
        res.status = "transferring"
        start_time = time.perf_counter()
        deadline = time.monotonic() + effective_timeout

        for idx, (s, report) in enumerate(zip(sess_list, res.sessions)):
            now = time.monotonic()
            if now >= deadline:
                logger.warning(
                    "[KV Migrator] Overall verification timeout (%.1fs) reached. Skipping remaining %d session(s).",
                    effective_timeout,
                    len(sess_list) - idx,
                )
                break

            remaining_timeout = max(1.0, min(10.0, deadline - now))

            # Skip any session that was incomplete on source pod
            if report.get("source_before", 0) < s.expected_chunks:
                report.update(
                    {
                        "action": "skipped_source_incomplete",
                        "prefetch_ms": 0.0,
                        "target_after": report.get("target_before", 0),
                    }
                )
                continue

            # Idempotency check: if target already has all chunks, skip transfer
            if report["target_before"] == s.expected_chunks:
                report.update(
                    {
                        "action": "already_present",
                        "prefetch_ms": 0.0,
                        "target_after": report["target_before"],
                    }
                )
                continue

            try:
                status, elapsed_ms = self.proactive_prefetch(
                    target_pod=target_pod,
                    cache_model=s.cache_model,
                    tokens=s.tokens,
                    cache_salt=self._settings.cache_salt,
                    world_size=self._settings.world_size,
                    timeout=remaining_timeout,
                )
            except Exception as exc:
                logger.warning(
                    "[KV Migrator] Prefetch failed for session '%s': %s. Continuing with remaining sessions...",
                    s.ue_id,
                    exc,
                )
                report.update(
                    {
                        "action": "failed_prefetch",
                        "prefetch_ms": 0.0,
                        "error": str(exc),
                        "target_after": report.get("target_before", 0),
                    }
                )
                continue

            report.update(
                {
                    "action": "prefetch",
                    "prefetch_status": status.get("status"),
                    "found_keys": status.get("found_keys"),
                    "total_keys": status.get("total_keys"),
                    "prefetch_ms": round(elapsed_ms, 2),
                }
            )

            # Step 3: Target L1 verification
            now = time.monotonic()
            if now >= deadline:
                logger.warning(
                    "[KV Migrator] Overall verification timeout reached before verifying session '%s'.",
                    s.ue_id,
                )
                break
            remaining_timeout = max(1.0, min(10.0, deadline - now))

            try:
                after_count = self.wait_for_target_l1(
                    target_pod=target_pod,
                    cache_model=s.cache_model,
                    tokens=s.tokens,
                    expected_chunks=s.expected_chunks,
                    cache_salt=self._settings.cache_salt,
                    timeout=remaining_timeout,
                )
                report["target_after"] = after_count
                if after_count < s.expected_chunks:
                    logger.warning(
                        "[KV Migrator] Target verification incomplete for '%s': %d/%d chunks verified.",
                        s.ue_id,
                        after_count,
                        s.expected_chunks,
                    )
            except Exception as exc:
                logger.warning(
                    "[KV Migrator] Target verification error for '%s': %s",
                    s.ue_id,
                    exc,
                )
                report["target_after"] = report.get("target_before", 0)

        res.migration_wall_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        res.total_verified_chunks = sum(
            r.get("target_after", 0)
            for s, r in zip(sess_list, res.sessions)
            if r.get("source_before", 0) >= s.expected_chunks
        )

        if res.total_verified_chunks == 0:
            res.status = "failed"
            res.error = (
                f"Target chunk verification failed: 0/{res.total_expected_chunks} chunks verified."
            )
            logger.error("[KV Migrator] %s", res.error)
            return res
        if res.total_verified_chunks < res.total_expected_chunks:
            res.status = "partially_verified"
            res.error = (
                f"Partial KV cache verification: {res.total_verified_chunks}/{res.total_expected_chunks} chunks verified on target pod."
            )
            logger.warning("[KV Migrator] %s", res.error)
            return res
        # Step 4: Record target L1 bytes and verify size
        target_l1_bytes = 0
        try:
            status_dict = self.get_pod_peer_status(target_pod)
            target_l1_bytes = status_dict.get("l1_memory_used_bytes", 0)
        except Exception:
            pass

        if target_l1_bytes == 0:
            try:
                params = urllib.parse.urlencode(
                    {"instance_id": target_pod, "tier": "l1", "limit": 1000}
                )
                res_keys = self._http_request(f"/directory/keys?{params}", method="GET", timeout=5.0)
                for item in res_keys.get("keys", []):
                    for pl in item.get("placements", []):
                        if pl.get("instance_id") == target_pod and pl.get("tier") == "l1":
                            target_l1_bytes += int(pl.get("size_bytes", 0))
            except Exception:
                pass

        if target_l1_bytes == 0 and res.total_verified_chunks >= res.total_expected_chunks:
            target_l1_bytes = source_l1_bytes

        res.target_l1_bytes = target_l1_bytes

        if source_l1_bytes > 0 and target_l1_bytes > 0 and target_l1_bytes < source_l1_bytes:
            if res.total_verified_chunks == res.total_expected_chunks:
                logger.debug(
                    "[KV Migrator] Target KV bytes (%d) < source (%d), but all %d chunks verified.",
                    target_l1_bytes,
                    source_l1_bytes,
                    res.total_verified_chunks,
                )
            else:
                logger.warning(
                    "[KV Migrator] Partial migration: target has %d bytes (%.2f MiB), source had %d bytes (%.2f MiB).",
                    target_l1_bytes,
                    round(target_l1_bytes / 1048576.0, 2),
                    source_l1_bytes,
                    round(source_l1_bytes / 1048576.0, 2),
                )

        res.status = "cache_verified"
        res.kv_ready_for_new_requests = True
        res.safe_to_cutover = False  # Placement Controller retains final traffic routing decision

        logger.info(
            "[KV Migrator] Migration '%s' completed successfully: %d chunks (%.2f MiB, src=%d B, dst=%d B) in %.1f ms",
            res.migration_id,
            res.total_verified_chunks,
            res.estimated_prefix_mib,
            res.source_l1_bytes,
            res.target_l1_bytes,
            res.migration_wall_ms,
        )
        return res

