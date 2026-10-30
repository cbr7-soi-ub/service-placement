"""Kubernetes API Orchestrator for workload placement via nodeSelector or spec.nodeName."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import time
from typing import Any

from kubernetes import client, config
from kubernetes.client.rest import ApiException
import yaml

from config.settings import KubernetesSettings
from engine.models import Workload
from orchestrator.kv_migrator import KVMigrationResult, KVSession, LMCacheKVMigrator

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ActuationResult:
    """Outcome of a Kubernetes API placement mutation."""

    success: bool
    workload_name: str
    namespace: str
    target_node: str
    mechanism: str
    dry_run: bool
    message: str


class KubernetesPlacementClient:
    """Interacts with kube-apiserver using the official `kubernetes` Python client.

    Supports:
      1. Cold-start bootstrap: if the target Deployment does not exist yet (404),
         loads its YAML manifest, injects `nodeSelector: {kubernetes.io/hostname: n*}`
         and `replicas`, and creates it in the cluster. If it exists with `replicas: 0`,
         scales it up and assigns `nodeSelector`.
      2. Warm rescheduling: patches `spec.template.spec.nodeSelector` to trigger
         Kubernetes RollingUpdate (`maxSurge: 1, maxUnavailable: 0` make-before-break).
      3. Direct Pod scheduling via `spec.nodeName` / `V1Binding` API for Pending pods.
    """

    def __init__(
        self,
        settings: KubernetesSettings | None = None,
        apps_v1: client.AppsV1Api | None = None,
        core_v1: client.CoreV1Api | None = None,
        kv_migrator: LMCacheKVMigrator | None = None,
    ) -> None:
        self._settings = settings or KubernetesSettings()
        self._apps_v1 = apps_v1
        self._core_v1 = core_v1
        self._kv_migrator = kv_migrator
        self._connected = False

        if self._apps_v1 is not None and self._core_v1 is not None:
            self._connected = True
        else:
            self._init_k8s_clients()

    def _init_k8s_clients(self) -> None:
        """Load Kubernetes credentials (in-cluster or kubeconfig) and initialize APIs."""
        try:
            if self._settings.in_cluster:
                config.load_incluster_config()
            else:
                config.load_kube_config(config_file=self._settings.kubeconfig_path)
            self._apps_v1 = client.AppsV1Api()
            self._core_v1 = client.CoreV1Api()
            self._connected = True
            logger.info("Initialized Kubernetes API client successfully.")
        except Exception as exc:
            self._connected = False
            logger.warning(
                "Could not load Kubernetes config (%s). Operating in dry-run simulation mode.",
                exc,
            )

    def get_current_deployment_node(
        self, deployment_name: str, namespace: str | None = None
    ) -> str | None:
        """Inspect K3s to determine which node currently hosts the Deployment, or None on cold start."""
        if not self._connected or self._apps_v1 is None:
            return None

        ns = namespace or self._settings.default_namespace
        try:
            dep = self._apps_v1.read_namespaced_deployment(
                name=deployment_name, namespace=ns
            )
            replicas = getattr(dep.spec, "replicas", 0) or 0
            if replicas <= 0:
                return None
            node_selector = (
                getattr(dep.spec.template.spec, "node_selector", None) or {}
            )
            if isinstance(node_selector, dict):
                val = node_selector.get(self._settings.node_selector_key)
                return str(val) if val is not None else None
            return None
        except ApiException as exc:
            if exc.status == 404:
                return None
            logger.warning(
                "Error reading Deployment '%s/%s': %s", ns, deployment_name, exc
            )
            return None

    def get_deployment_replica_status(
        self, deployment_name: str, namespace: str | None = None
    ) -> tuple[int, int, int]:
        """Query Kubernetes for Deployment replica counts: (ready, pending, desired)."""
        if not self._connected or self._apps_v1 is None:
            return (1, 0, 1)

        ns = namespace or self._settings.default_namespace
        try:
            dep = self._apps_v1.read_namespaced_deployment(
                name=deployment_name, namespace=ns
            )
            desired = getattr(dep.spec, "replicas", 0) or 0
            ready = getattr(dep.status, "ready_replicas", 0) or 0
            pending = max(0, desired - ready)
            return (ready, pending, desired)
        except ApiException as exc:
            if exc.status == 404:
                return (0, 0, 0)
            logger.warning(
                "Error reading replica status for '%s/%s': %s", ns, deployment_name, exc
            )
            return (1, 0, 1)

    def get_deployment_pod_nodes(
        self, deployment_name: str, namespace: str | None = None
    ) -> list[str]:
        """Query Kubernetes for node names currently hosting active pods of this Deployment."""
        if not self._connected or self._core_v1 is None:
            return []

        ns = namespace or self._settings.default_namespace
        try:
            pods = self._core_v1.list_namespaced_pod(
                namespace=ns,
                label_selector=f"app={deployment_name}",
            )
            return [
                p.spec.node_name
                for p in pods.items
                if p.spec
                and p.spec.node_name
                and p.metadata
                and p.metadata.deletion_timestamp is None
                and p.status
                and p.status.phase in ("Running", "Pending")
            ]
        except Exception as exc:
            logger.debug("Error listing pod nodes for '%s/%s': %s", ns, deployment_name, exc)
            return []


    def _create_deployment_from_manifest(
        self,
        deployment_name: str,
        namespace: str,
        target_node: str,
        node_selector: dict[str, str],
    ) -> ActuationResult:
        """Bootstrap a non-existent Deployment from its YAML manifest onto `target_node`."""
        manifest_path = self._settings.manifest_path
        if manifest_path:
            manifest_path = os.path.expanduser(manifest_path)
        if not manifest_path or not Path(manifest_path).is_file():
            msg = (
                f"Cold-start failed: Deployment '{namespace}/{deployment_name}' not found (404) "
                f"and manifest file '{manifest_path}' does not exist."
            )
            logger.error(msg)
            return ActuationResult(
                success=False,
                workload_name=deployment_name,
                namespace=namespace,
                target_node=target_node,
                mechanism="cold-start-manifest-create",
                dry_run=False,
                message=msg,
            )

        with open(manifest_path, encoding="utf-8") as f:
            docs = list(yaml.safe_load_all(f))

        deployment_doc: dict[str, Any] | None = None
        service_docs: list[dict[str, Any]] = []
        for doc in docs:
            if not isinstance(doc, dict):
                continue
            kind = doc.get("kind")
            meta_name = doc.get("metadata", {}).get("name")
            if kind == "Deployment" and (
                meta_name == deployment_name or deployment_doc is None
            ):
                deployment_doc = doc
            elif kind == "Service":
                service_docs.append(doc)

        if deployment_doc is None:
            msg = f"No Deployment resource found inside manifest '{manifest_path}'."
            logger.error(msg)
            return ActuationResult(
                success=False,
                workload_name=deployment_name,
                namespace=namespace,
                target_node=target_node,
                mechanism="cold-start-manifest-create",
                dry_run=False,
                message=msg,
            )

        deployment_doc.setdefault("metadata", {})["name"] = deployment_name
        deployment_doc["metadata"]["namespace"] = namespace
        spec = deployment_doc.setdefault("spec", {})
        spec["replicas"] = self._settings.default_replicas
        pod_spec = spec.setdefault("template", {}).setdefault("spec", {})
        existing_selector = pod_spec.get("nodeSelector") or {}
        if node_selector:
            existing_selector.update(node_selector)
        existing_selector.pop("site", None)
        pod_spec["nodeSelector"] = existing_selector
        affinity: dict[str, Any] = {
            "podAntiAffinity": {
                "requiredDuringSchedulingIgnoredDuringExecution": [
                    {
                        "labelSelector": {
                            "matchExpressions": [
                                {
                                    "key": "app",
                                    "operator": "In",
                                    "values": [deployment_name],
                                }
                            ]
                        },
                        "topologyKey": "kubernetes.io/hostname",
                    }
                ]
            }
        }
        if target_node:
            affinity["nodeAffinity"] = {
                "preferredDuringSchedulingIgnoredDuringExecution": [
                    {
                        "weight": 100,
                        "preference": {
                            "matchExpressions": [
                                {
                                    "key": self._settings.node_selector_key,
                                    "operator": "In",
                                    "values": [target_node],
                                }
                            ]
                        },
                    }
                ]
            }
        pod_spec["affinity"] = affinity

        try:
            assert self._apps_v1 is not None
            self._apps_v1.create_namespaced_deployment(
                namespace=namespace,
                body=deployment_doc,
            )
            if self._core_v1 is not None:
                for svc_doc in service_docs:
                    try:
                        self._core_v1.create_namespaced_service(
                            namespace=namespace, body=svc_doc
                        )
                    except ApiException as svc_exc:
                        if svc_exc.status != 409:  # Ignore AlreadyExists
                            logger.debug("Service creation skipped: %s", svc_exc)

            msg = (
                f"[COLD-START] Created Deployment '{namespace}/{deployment_name}' "
                f"(replicas={spec['replicas']}) on node '{target_node}' "
                f"with nodeSelector={pod_spec['nodeSelector']}"
            )
            logger.info(msg)
            return ActuationResult(
                success=True,
                workload_name=deployment_name,
                namespace=namespace,
                target_node=target_node,
                mechanism="cold-start-manifest-create",
                dry_run=False,
                message=msg,
            )
        except ApiException as exc:
            msg = (
                f"Kubernetes API error creating Deployment '{namespace}/{deployment_name}' "
                f"from manifest: status={exc.status}, reason={exc.reason}"
            )
            logger.error(msg)
            return ActuationResult(
                success=False,
                workload_name=deployment_name,
                namespace=namespace,
                target_node=target_node,
                mechanism="cold-start-manifest-create",
                dry_run=False,
                message=msg,
            )

    def patch_deployment_node_selector(
        self,
        deployment_name: str,
        target_node: str,
        namespace: str | None = None,
        extra_selectors: dict[str, str] | None = None,
    ) -> ActuationResult:
        """Patch a Deployment's `spec.template.spec.nodeSelector` (or create it on cold-start 404)."""
        ns = namespace or self._settings.default_namespace
        node_selector = {self._settings.node_selector_key: target_node}
        if extra_selectors:
            node_selector.update(extra_selectors)

        patch_body: dict[str, Any] = {
            "spec": {
                "template": {
                    "spec": {
                        "nodeSelector": node_selector,
                    }
                }
            }
        }

        if self._settings.dry_run or not self._connected or self._apps_v1 is None:
            msg = (
                f"[DRY-RUN] Placed Deployment '{ns}/{deployment_name}' "
                f"nodeSelector -> {node_selector}"
            )
            logger.info(msg)
            return ActuationResult(
                success=True,
                workload_name=deployment_name,
                namespace=ns,
                target_node=target_node,
                mechanism="deployment-nodeSelector",
                dry_run=True,
                message=msg,
            )

        try:
            current_dep = self._apps_v1.read_namespaced_deployment(
                name=deployment_name, namespace=ns
            )
            curr_replicas = getattr(current_dep.spec, "replicas", 0) or 0
            if curr_replicas <= 0:
                target_replicas = max(1, self._settings.default_replicas)
                patch_body["spec"]["replicas"] = target_replicas
                logger.info(
                    "Deployment '%s/%s' currently has %d replicas; scaling up to %d.",
                    ns,
                    deployment_name,
                    curr_replicas,
                    target_replicas,
                )

            self._apps_v1.patch_namespaced_deployment(
                name=deployment_name,
                namespace=ns,
                body=patch_body,
            )
            replicas_msg = f" and scaled to {patch_body['spec']['replicas']}" if "replicas" in patch_body["spec"] else ""
            msg = (
                f"Patched Deployment '{ns}/{deployment_name}' "
                f"nodeSelector -> {node_selector}{replicas_msg}"
            )
            logger.info(msg)
            return ActuationResult(
                success=True,
                workload_name=deployment_name,
                namespace=ns,
                target_node=target_node,
                mechanism="deployment-nodeSelector",
                dry_run=False,
                message=msg,
            )
        except ApiException as exc:
            if exc.status == 404:
                logger.info(
                    "Deployment '%s/%s' not found (cold start). Bootstrapping from manifest...",
                    ns,
                    deployment_name,
                )
                return self._create_deployment_from_manifest(
                    deployment_name=deployment_name,
                    namespace=ns,
                    target_node=target_node,
                    node_selector=node_selector,
                )
            msg = (
                f"Kubernetes API error patching Deployment '{ns}/{deployment_name}': "
                f"status={exc.status}, reason={exc.reason}"
            )
            logger.error(msg)
            return ActuationResult(
                success=False,
                workload_name=deployment_name,
                namespace=ns,
                target_node=target_node,
                mechanism="deployment-nodeSelector",
                dry_run=False,
                message=msg,
            )

    def migrate_deployment_with_kv(
        self,
        deployment_name: str,
        source_node: str,
        target_node: str,
        namespace: str | None = None,
        sessions: list[KVSession] | None = None,
        dry_run: bool | None = None,
        target_ready_timeout: float = 180.0,
    ) -> ActuationResult:
        """Execute proactive LMCache KV cache migration followed by node relocation."""
        ns = namespace or self._settings.default_namespace
        is_dry = self._settings.dry_run if dry_run is None else dry_run

        if is_dry or not self._connected or self._apps_v1 is None or self._core_v1 is None:
            mig_result = None
            if self._kv_migrator is not None:
                try:
                    mig_result = self._kv_migrator.migrate_sessions(
                        source_pod=f"{deployment_name}-source-pod",
                        target_pod=f"{deployment_name}-target-pod",
                        sessions=sessions,
                        execute=False,
                    )
                except Exception as exc:
                    logger.debug("Dry-run KV preflight preview error: %s", exc)

            chunks_info = (
                f" ({mig_result.total_expected_chunks} chunks previewed)"
                if mig_result
                else ""
            )
            msg = (
                f"[DRY-RUN] [LMCACHE-KV-MIGRATION] Migrated '{ns}/{deployment_name}' "
                f"from '{source_node}' to '{target_node}' with LMCache KV Cache{chunks_info}"
            )
            logger.info(msg)
            return ActuationResult(
                success=True,
                workload_name=deployment_name,
                namespace=ns,
                target_node=target_node,
                mechanism="lmcache-kv-migration",
                dry_run=True,
                message=msg,
            )

        if self._kv_migrator is None:
            logger.warning(
                "LMCache KV Migrator not configured. Falling back to standard nodeSelector patch."
            )
            return self.patch_deployment_node_selector(
                deployment_name=deployment_name,
                target_node=target_node,
                namespace=ns,
            )

        try:
            # 1. Discover current active pod on source_node
            pods = self._core_v1.list_namespaced_pod(
                namespace=ns,
                label_selector=f"app={deployment_name}",
            )
            source_pod_obj = next(
                (
                    p
                    for p in pods.items
                    if getattr(getattr(p, "spec", None), "node_name", None) == source_node
                    and p.metadata.deletion_timestamp is None
                ),
                None,
            )
            if source_pod_obj is None:
                source_pod_obj = next(
                    (
                        p
                        for p in pods.items
                        if getattr(getattr(p, "spec", None), "node_name", None)
                        not in (None, target_node)
                        and getattr(getattr(p, "status", None), "phase", None) == "Running"
                        and p.metadata.deletion_timestamp is None
                    ),
                    None,
                )

            if (
                source_pod_obj is None
                or not source_pod_obj.metadata
                or not source_pod_obj.metadata.name
            ):
                logger.warning(
                    "[LMCACHE-KV-MIGRATION] Could not locate active source pod on '%s'. "
                    "Falling back to standard RollingUpdate.",
                    source_node,
                )
                return self.patch_deployment_node_selector(
                    deployment_name=deployment_name,
                    target_node=target_node,
                    namespace=ns,
                )

            source_pod = source_pod_obj.metadata.name
            source_pod_ip = getattr(getattr(source_pod_obj, "status", None), "pod_ip", None)
            actual_source_node = (
                getattr(getattr(source_pod_obj, "spec", None), "node_name", None)
                or source_node
            )
            logger.info(
                "[LMCACHE-KV-MIGRATION] Identified source pod '%s' on node '%s'.",
                source_pod,
                actual_source_node,
            )

            # Ensure source pod has active L1 KV session chunks warmed prior to migration
            # Only run if registry_path is explicitly configured or explicit sessions passed
            if isinstance(source_pod_ip, str) and source_pod_ip:
                if sessions is not None or (self._kv_migrator and self._kv_migrator._settings.registry_path):
                    sessions = self._kv_migrator.ensure_source_sessions_warm(
                        source_pod=source_pod,
                        source_pod_ip=source_pod_ip,
                        sessions=sessions,
                    )

            original_node_selector: dict[str, Any] | None = None
            try:
                curr_dep = self._apps_v1.read_namespaced_deployment(
                    name=deployment_name, namespace=ns
                )
                raw_spec = getattr(curr_dep, "spec", None)
                raw_tmpl = getattr(raw_spec, "template", None) if raw_spec else None
                raw_tmpl_spec = getattr(raw_tmpl, "spec", None) if raw_tmpl else None
                raw_sel = (
                    getattr(raw_tmpl_spec, "node_selector", None)
                    if raw_tmpl_spec
                    else None
                )
                if isinstance(raw_sel, dict):
                    original_node_selector = dict(raw_sel)
            except Exception as read_exc:
                logger.debug("Could not read original nodeSelector before migration: %s", read_exc)

            # Compute dynamic responsive timeouts based on source pod L1 cache size
            hold_seconds, verify_timeout = self._kv_migrator.compute_responsive_timeouts(
                source_pod=source_pod, sessions=sessions
            )

            # 2. Trigger controlled RollingUpdate to target_node with responsive minReadySeconds and maxUnavailable=0.
            # Because maxUnavailable=0 and minReadySeconds=hold_seconds, Kubernetes creates the new target pod on
            # target_node (via maxSurge=1) and is forbidden from terminating source_pod for hold_seconds
            # after target_pod becomes Ready—giving us a safe parallel window to migrate L1 KV chunks
            # without needing a second template rollout during cutover.
            patch_target: dict[str, Any] = {
                "spec": {
                    "replicas": 1,
                    "minReadySeconds": hold_seconds,
                    "strategy": {
                        "type": "RollingUpdate",
                        "rollingUpdate": {
                            "maxSurge": 1,
                            "maxUnavailable": 0,
                        },
                    },
                    "template": {
                        "spec": {
                            "nodeSelector": {
                                "hardware-type": "gpu",
                                "site": None,
                                self._settings.node_selector_key: target_node,
                            },
                        }
                    },
                }
            }

            self._apps_v1.patch_namespaced_deployment(
                name=deployment_name,
                namespace=ns,
                body=patch_target,
            )
            logger.info(
                "[LMCACHE-KV-MIGRATION] Launching target pod on '%s' (responsive minReadySeconds=%ds hold on source pod '%s', verify_timeout=%.1fs)...",
                target_node,
                hold_seconds,
                source_pod,
                verify_timeout,
            )

            # 3. Wait for the new pod on target_node to become Ready
            ready_timeout = (
                target_ready_timeout
                if target_ready_timeout is not None
                else getattr(
                    getattr(self._kv_migrator, "_settings", None),
                    "target_ready_timeout",
                    180.0,
                )
            )
            deadline = time.monotonic() + ready_timeout
            target_pod_name: str | None = None
            target_pod_ip: str | None = None

            while time.monotonic() < deadline:
                current_pods = self._core_v1.list_namespaced_pod(
                    namespace=ns,
                    label_selector=f"app={deployment_name}",
                )
                for p in current_pods.items:
                    p_node = getattr(getattr(p, "spec", None), "node_name", None)
                    p_phase = getattr(getattr(p, "status", None), "phase", None)
                    p_name = getattr(getattr(p, "metadata", None), "name", None)
                    p_ip = getattr(getattr(p, "status", None), "pod_ip", None)
                    conditions = (
                        getattr(getattr(p, "status", None), "conditions", []) or []
                    )
                    is_ready = any(
                        getattr(c, "type", None) == "Ready"
                        and getattr(c, "status", None) == "True"
                        for c in conditions
                    )
                    if (
                        p_node == target_node
                        and p_name != source_pod
                        and p_phase == "Running"
                        and is_ready
                        and p.metadata.deletion_timestamp is None
                    ):
                        target_pod_name = p_name
                        target_pod_ip = p_ip if isinstance(p_ip, str) else None
                        break
                if target_pod_name:
                    break
                time.sleep(1.0)

            if not target_pod_name:
                err_msg = (
                    f"Timed out after {ready_timeout:.0f}s waiting for target pod "
                    f"to become Ready on '{target_node}'."
                )
                logger.error(
                    "[LMCACHE-KV-MIGRATION] %s Reverting to 1 replica on source node.",
                    err_msg,
                )
                # Revert back to 1 replica on source node
                revert_selector = (
                    original_node_selector
                    if original_node_selector is not None
                    else {
                        "hardware-type": "gpu",
                        "site": None,
                        self._settings.node_selector_key: actual_source_node,
                    }
                )
                self._apps_v1.patch_namespaced_deployment(
                    name=deployment_name,
                    namespace=ns,
                    body={
                        "spec": {
                            "replicas": 1,
                            "minReadySeconds": 0,
                            "template": {
                                "spec": {
                                    "nodeSelector": revert_selector,
                                }
                            },
                        }
                    },
                )
                # Clean up any lingering target or pending pod on target_node
                try:
                    lingering_pods = self._core_v1.list_namespaced_pod(
                        namespace=ns,
                        label_selector=f"app={deployment_name}",
                    )
                    for lp in lingering_pods.items:
                        lp_node = getattr(getattr(lp, "spec", None), "node_name", None)
                        lp_name = getattr(getattr(lp, "metadata", None), "name", None)
                        lp_phase = getattr(getattr(lp, "status", None), "phase", None)
                        if lp_name and lp_name != source_pod:
                            if lp_node == target_node or lp_phase == "Pending":
                                self._core_v1.delete_namespaced_pod(name=lp_name, namespace=ns)
                except Exception as clean_exc:
                    logger.debug("Error cleaning up pods on revert: %s", clean_exc)

                return ActuationResult(
                    success=False,
                    workload_name=deployment_name,
                    namespace=ns,
                    target_node=target_node,
                    mechanism="lmcache-kv-migration",
                    dry_run=False,
                    message=err_msg,
                )

            logger.info(
                "[LMCACHE-KV-MIGRATION] Target pod '%s' is Ready on '%s'. Warming up LMCache heartbeat & checking registration...",
                target_pod_name,
                target_node,
            )

            # 4. Warm up target pod vLLM / LMCache heartbeat and wait for Coordinator registration
            if target_pod_ip:
                self._kv_migrator.warmup_pod_heartbeat(target_pod_ip)

            coord_deadline = time.monotonic() + 15.0
            registered = False
            while time.monotonic() < coord_deadline:
                if self._kv_migrator.is_instance_registered(target_pod_name):
                    registered = True
                    break
                time.sleep(0.5)

            if not registered:
                logger.warning(
                    "[LMCACHE-KV-MIGRATION] Target pod '%s' not yet in Coordinator /instances. Proceeding anyway...",
                    target_pod_name,
                )

            # 5. Execute KV Cache Migration while source_pod is still held alive by minReadySeconds
            mig_result = self._kv_migrator.migrate_sessions(
                source_pod=source_pod,
                target_pod=target_pod_name,
                sessions=sessions,
                execute=True,
                verify_timeout=verify_timeout,
            )

            if mig_result.status not in ("cache_verified", "skipped"):
                err_msg = f"LMCache KV migration failed: {mig_result.error}"
                logger.error("[LMCACHE-KV-MIGRATION] %s", err_msg)
                if not self._kv_migrator._settings.fallback_on_failure:
                    # Abort: revert deployment to source node and clean up target pod
                    revert_selector = (
                        original_node_selector
                        if original_node_selector is not None
                        else {
                            "hardware-type": "gpu",
                            "site": None,
                            self._settings.node_selector_key: actual_source_node,
                        }
                    )
                    self._apps_v1.patch_namespaced_deployment(
                        name=deployment_name,
                        namespace=ns,
                        body={
                            "spec": {
                                "replicas": 1,
                                "minReadySeconds": 0,
                                "template": {
                                    "spec": {
                                        "nodeSelector": revert_selector,
                                    }
                                },
                            }
                        },
                    )
                    self._core_v1.delete_namespaced_pod(
                        name=target_pod_name, namespace=ns
                    )
                    return ActuationResult(
                        success=False,
                        workload_name=deployment_name,
                        namespace=ns,
                        target_node=target_node,
                        mechanism="lmcache-kv-migration",
                        dry_run=False,
                        message=err_msg,
                    )
                logger.warning(
                    "[LMCACHE-KV-MIGRATION] Fallback enabled: proceeding with cold cutover to target pod."
                )

            # 6. Cutover traffic: Clear minReadySeconds=0 (without mutating spec.template!) and delete source_pod
            cutover_patch = {
                "spec": {
                    "replicas": 1,
                    "minReadySeconds": 0,
                }
            }
            self._apps_v1.patch_namespaced_deployment(
                name=deployment_name,
                namespace=ns,
                body=cutover_patch,
            )

            try:
                self._core_v1.delete_namespaced_pod(name=source_pod, namespace=ns)
                logger.info(
                    "[LMCACHE-KV-MIGRATION] Deleted source pod '%s' on '%s'.",
                    source_pod,
                    actual_source_node,
                )
            except Exception as del_exc:
                logger.debug("Source pod deletion notice: %s", del_exc)

            success_msg = (
                f"Successfully migrated '{ns}/{deployment_name}' from '{source_node}' to '{target_node}' "
                f"with LMCache KV Cache ({mig_result.total_verified_chunks} chunks verified, "
                f"{mig_result.estimated_prefix_mib:.2f} MiB in {mig_result.migration_wall_ms:.1f}ms)."
            )
            logger.info("[LMCACHE-KV-MIGRATION] %s", success_msg)
            return ActuationResult(
                success=True,
                workload_name=deployment_name,
                namespace=ns,
                target_node=target_node,
                mechanism="lmcache-kv-migration",
                dry_run=False,
                message=success_msg,
            )

        except Exception as exc:
            msg = f"Unexpected error during KV migration of '{ns}/{deployment_name}': {exc}"
            logger.error(msg)
            return ActuationResult(
                success=False,
                workload_name=deployment_name,
                namespace=ns,
                target_node=target_node,
                mechanism="lmcache-kv-migration",
                dry_run=False,
                message=msg,
            )

    def bind_pod_to_node(
        self,
        pod_name: str,
        target_node: str,
        namespace: str | None = None,
    ) -> ActuationResult:
        """Assign a Pod to `target_node` via Kubernetes V1Binding / spec.nodeName mutation."""
        ns = namespace or self._settings.default_namespace

        if self._settings.dry_run or not self._connected or self._core_v1 is None:
            msg = (
                f"[DRY-RUN] Bound Pod '{ns}/{pod_name}' spec.nodeName -> '{target_node}'"
            )
            logger.info(msg)
            return ActuationResult(
                success=True,
                workload_name=pod_name,
                namespace=ns,
                target_node=target_node,
                mechanism="pod-nodeName-binding",
                dry_run=True,
                message=msg,
            )

        try:
            target_ref = client.V1ObjectReference(
                api_version="v1",
                kind="Node",
                name=target_node,
            )
            meta = client.V1ObjectMeta(name=pod_name, namespace=ns)
            binding = client.V1Binding(metadata=meta, target=target_ref)
            self._core_v1.create_namespaced_binding(
                namespace=ns,
                body=binding,
                _preload_content=False,
            )
            msg = f"Bound Pod '{ns}/{pod_name}' spec.nodeName -> '{target_node}'"
            logger.info(msg)
            return ActuationResult(
                success=True,
                workload_name=pod_name,
                namespace=ns,
                target_node=target_node,
                mechanism="pod-nodeName-binding",
                dry_run=False,
                message=msg,
            )
        except ApiException as exc:
            msg = (
                f"Kubernetes API error binding Pod '{ns}/{pod_name}' to '{target_node}': "
                f"status={exc.status}, reason={exc.reason}"
            )
            logger.error(msg)
            return ActuationResult(
                success=False,
                workload_name=pod_name,
                namespace=ns,
                target_node=target_node,
                mechanism="pod-nodeName-binding",
                dry_run=False,
                message=msg,
            )

    def place_workload(self, workload: Workload, target_node: str) -> ActuationResult:
        """Execute placement of `workload` onto `target_node` based on `workload.target_kind`."""
        if workload.target_kind.lower() == "pod":
            return self.bind_pod_to_node(
                pod_name=workload.name,
                target_node=target_node,
                namespace=workload.namespace,
            )
        if self._kv_migrator and self._kv_migrator.enabled:
            current_nodes = self.get_deployment_pod_nodes(
                deployment_name=workload.name,
                namespace=workload.namespace,
            )
            if current_nodes and current_nodes[0] != target_node:
                return self.migrate_deployment_with_kv(
                    deployment_name=workload.name,
                    source_node=current_nodes[0],
                    target_node=target_node,
                    namespace=workload.namespace,
                )
        return self.patch_deployment_node_selector(
            deployment_name=workload.name,
            target_node=target_node,
            namespace=workload.namespace,
        )

    def scale_deployment_replicas(
        self,
        deployment_name: str,
        replicas: int,
        namespace: str | None = None,
    ) -> ActuationResult:
        """Directly adjust spec.replicas for a Deployment without mutating template."""
        ns = namespace or self._settings.default_namespace
        if self._settings.dry_run or not self._connected or self._apps_v1 is None:
            msg = f"[DRY-RUN] Scaled '{ns}/{deployment_name}' to replicas={replicas}"
            logger.info(msg)
            return ActuationResult(
                success=True,
                workload_name=deployment_name,
                namespace=ns,
                target_node="",
                mechanism="scale-deployment-replicas",
                dry_run=True,
                message=msg,
            )
        try:
            self._apps_v1.patch_namespaced_deployment(
                name=deployment_name,
                namespace=ns,
                body={"spec": {"replicas": replicas}},
            )
            msg = f"Scaled '{ns}/{deployment_name}' -> replicas={replicas}"
            logger.info(msg)
            return ActuationResult(
                success=True,
                workload_name=deployment_name,
                namespace=ns,
                target_node="",
                mechanism="scale-deployment-replicas",
                dry_run=False,
                message=msg,
            )
        except Exception as exc:
            msg = f"Failed scaling '{ns}/{deployment_name}' to replicas={replicas}: {exc}"
            logger.error(msg)
            return ActuationResult(
                success=False,
                workload_name=deployment_name,
                namespace=ns,
                target_node="",
                mechanism="scale-deployment-replicas",
                dry_run=False,
                message=msg,
            )

    def deschedule_worst_pod(
        self,
        deployment_name: str,
        namespace: str | None = None,
        node_scores: dict[str, float] | None = None,
        target_nodes: list[str] | None = None,
        deschedule_nodes: list[str] | None = None,
    ) -> ActuationResult:
        """Identify and destroy the pod running on the lowest-scoring (worst) node."""
        ns = namespace or self._settings.default_namespace
        worst_name = "unknown"
        if deschedule_nodes:
            worst_name = deschedule_nodes[0]
        elif node_scores:
            worst_name = min(node_scores.items(), key=lambda x: x[1])[0]
        elif target_nodes:
            worst_name = target_nodes[-1]

        if self._settings.dry_run or not self._connected or self._core_v1 is None:
            msg = f"[DRY-RUN] [DESCHEDULER] Evicted pod on worst-scoring node '{worst_name}'"
            logger.info(msg)
            return ActuationResult(
                success=True,
                workload_name=deployment_name,
                namespace=ns,
                target_node=worst_name,
                mechanism="descheduler-pod-eviction",
                dry_run=True,
                message=msg,
            )

        try:
            pods = self._core_v1.list_namespaced_pod(
                namespace=ns,
                label_selector=f"app={deployment_name}",
            )
            active_pods = [
                p for p in pods.items
                if p.metadata and p.metadata.deletion_timestamp is None and p.spec and p.spec.node_name
            ]
            def is_pod_ready(p: Any) -> bool:
                status = getattr(p, "status", None)
                if status is None:
                    return True
                phase = getattr(status, "phase", None)
                if isinstance(phase, str) and phase != "Running":
                    return False
                conds = getattr(status, "conditions", None)
                if isinstance(conds, list):
                    return any(
                        getattr(c, "type", None) == "Ready" and getattr(c, "status", None) == "True"
                        for c in conds
                    )
                return True

            ready_pods = [p for p in active_pods if is_pod_ready(p)]
            if len(ready_pods) <= 1:
                msg = f"[DESCHEDULER] Skipped: only {len(ready_pods)} ready pod(s) remaining for '{ns}/{deployment_name}'. Waiting for replacement to become Ready (make-before-break)."
                logger.info(msg)
                return ActuationResult(
                    success=False,
                    workload_name=deployment_name,
                    namespace=ns,
                    target_node="",
                    mechanism="descheduler-pod-eviction",
                    dry_run=False,
                    message=msg,
                )

            target_set = set(target_nodes or [])

            # Descheduler only evicts pods on nodes NOT in target_nodes!
            # If all running pods are already on target_nodes, eviction is skipped.
            candidate_pods = [
                p for p in active_pods
                if not target_set or p.spec.node_name not in target_set
            ]
            if not candidate_pods:
                msg = (
                    f"[DESCHEDULER] All active pods ({[p.spec.node_name for p in active_pods]}) "
                    f"are running on target nodes {list(target_set)}. Eviction skipped."
                )
                logger.info(msg)
                return ActuationResult(
                    success=True,
                    workload_name=deployment_name,
                    namespace=ns,
                    target_node="",
                    mechanism="descheduler-pod-eviction",
                    dry_run=False,
                    message=msg,
                )

            candidate_pods.sort(
                key=lambda pod: (node_scores or {}).get(pod.spec.node_name, 1.0)
            )
            worst_pod = candidate_pods[0]
            pod_name = worst_pod.metadata.name
            node_name = worst_pod.spec.node_name
            score_val = (node_scores or {}).get(node_name, 0.0)

            logger.info(
                "[DESCHEDULER] Selected pod '%s' on worst-scoring node '%s' (Score=%.2f) for termination.",
                pod_name, node_name, score_val
            )

            # 1. Annotate with lowest deletion cost so Kubernetes replica manager prioritizes it
            try:
                self._core_v1.patch_namespaced_pod(
                    name=pod_name,
                    namespace=ns,
                    body={"metadata": {"annotations": {"controller.kubernetes.io/pod-deletion-cost": "-1000"}}},
                )
            except Exception as ann_exc:
                logger.debug("Failed annotating pod deletion cost: %s", ann_exc)

            # 2. Directly delete the worst pod so it begins terminating immediately
            self._core_v1.delete_namespaced_pod(name=pod_name, namespace=ns)
            msg = (
                f"[DESCHEDULER] Destroyed pod '{pod_name}' on worst-scoring node '{node_name}' "
                f"(Score={score_val:.2f})."
            )
            logger.info(msg)
            return ActuationResult(
                success=True,
                workload_name=deployment_name,
                namespace=ns,
                target_node=node_name,
                mechanism="descheduler-pod-eviction",
                dry_run=False,
                message=msg,
            )
        except Exception as exc:
            msg = f"Failed descheduling pod for '{ns}/{deployment_name}': {exc}"
            logger.error(msg)
            return ActuationResult(
                success=False,
                workload_name=deployment_name,
                namespace=ns,
                target_node="",
                mechanism="descheduler-pod-eviction",
                dry_run=False,
                message=msg,
            )

    def actuate_policy_decision(
        self,
        workload: Workload,
        target_replicas: int,
        target_nodes: list[str],
        scale_direction: str,
        deschedule_nodes: list[str] | None = None,
        node_scores: dict[str, float] | None = None,
    ) -> ActuationResult:
        """Actuate policy decision: scale Deployment replicas and enforce node placement."""
        ns = workload.namespace
        dep_name = workload.name

        if self._settings.dry_run or not self._connected or self._apps_v1 is None:
            desched_msg = f", descheduled={deschedule_nodes}" if deschedule_nodes else ""
            msg = (
                f"[DRY-RUN] Actuated policy for '{ns}/{dep_name}': "
                f"target_replicas={target_replicas}, nodes={target_nodes}, direction={scale_direction}{desched_msg}"
            )
            logger.info(msg)
            return ActuationResult(
                success=True,
                workload_name=dep_name,
                namespace=ns,
                target_node=",".join(target_nodes),
                mechanism="policy-actuation",
                dry_run=True,
                message=msg,
            )

        # Check if Deployment exists
        try:
            current_dep = self._apps_v1.read_namespaced_deployment(
                name=dep_name, namespace=ns
            )
        except ApiException as exc:
            if exc.status == 404:
                first_node = target_nodes[0] if target_nodes else "gnb-2"
                return self._create_deployment_from_manifest(
                    deployment_name=dep_name,
                    namespace=ns,
                    target_node=first_node,
                    node_selector={"hardware-type": "gpu"},
                )
            msg = f"Error reading Deployment '{ns}/{dep_name}': status={exc.status}, reason={exc.reason}"
            logger.error(msg)
            return ActuationResult(
                success=False,
                workload_name=dep_name,
                namespace=ns,
                target_node=",".join(target_nodes),
                mechanism="policy-actuation",
                dry_run=False,
                message=msg,
            )

        curr_replicas = getattr(current_dep.spec, "replicas", 0) or 0
        raw_selector = getattr(getattr(getattr(current_dep, "spec", None), "template", None), "spec", None)
        raw_node_selector = getattr(raw_selector, "node_selector", None) if raw_selector else None
        current_selector = raw_node_selector if isinstance(raw_node_selector, dict) else {}
        has_hostname_pin = bool(current_selector.get(self._settings.node_selector_key)) or bool(
            current_selector.get("site")
        )

        # Check if nodeAffinity has a restrictive requiredDuringScheduling term that blocks multi-node scaling
        has_restrictive_node_affinity = False
        current_affinity_nodes = set()
        raw_affinity = getattr(raw_selector, "affinity", None) if raw_selector else None
        raw_node_aff = getattr(raw_affinity, "node_affinity", None) if raw_affinity else None
        req_aff = getattr(raw_node_aff, "required_during_scheduling_ignored_during_execution", None) if raw_node_aff else None
        terms = getattr(req_aff, "node_selector_terms", None) if req_aff else None
        if isinstance(terms, list) and terms:
            for term in terms:
                exprs = getattr(term, "match_expressions", None) or []
                for expr in exprs:
                    if getattr(expr, "key", None) == self._settings.node_selector_key:
                        vals = getattr(expr, "values", None) or []
                        current_affinity_nodes.update(vals)
                        if target_replicas > 1 and len(vals) < target_replicas:
                            has_restrictive_node_affinity = True
        template_matches_target = bool(target_nodes) and current_affinity_nodes == set(target_nodes)

        if curr_replicas == target_replicas and scale_direction == "NONE":
            # If an explicit single-replica hostname pin exists (or KV migrator is enabled) and target node changed
            if target_replicas == 1 and target_nodes:
                new_target = target_nodes[0]
                curr_target = current_selector.get(self._settings.node_selector_key)
                if curr_target is None and self._kv_migrator and self._kv_migrator.enabled:
                    site_val = current_selector.get("site")
                    if site_val == "core":
                        curr_target = "core-5g"
                    elif site_val:
                        curr_target = site_val
                    elif deschedule_nodes:
                        curr_target = deschedule_nodes[0]
                    else:
                        active_nodes = self.get_deployment_pod_nodes(dep_name, ns)
                        if active_nodes:
                            curr_target = active_nodes[0]
                if curr_target is not None and curr_target != new_target:
                    if self._kv_migrator and self._kv_migrator.enabled:
                        logger.info(
                            "[MIGRATION] Target node changed from '%s' to '%s' with LMCache KV Migration enabled...",
                            curr_target,
                            new_target,
                        )
                        return self.migrate_deployment_with_kv(
                            deployment_name=dep_name,
                            source_node=curr_target,
                            target_node=new_target,
                            namespace=ns,
                        )
                    logger.info(
                        "[MIGRATION] Target node changed from '%s' to '%s'. Patching Deployment nodeSelector...",
                        curr_target,
                        new_target,
                    )
                    return self.patch_deployment_node_selector(
                        deployment_name=dep_name,
                        target_node=new_target,
                        namespace=ns,
                    )

            # If multi-replica descheduler eviction is requested without scaling down
            if deschedule_nodes:
                return self.deschedule_worst_pod(
                    deployment_name=dep_name,
                    namespace=ns,
                    node_scores=node_scores,
                    target_nodes=target_nodes,
                    deschedule_nodes=deschedule_nodes,
                )

            # If target_replicas > 1 but template still has single-host pin or restrictive affinity, proceed to patch template
            if not (target_replicas > 1 and (has_hostname_pin or has_restrictive_node_affinity)):
                msg = (
                    f"Deployment '{ns}/{dep_name}' already at target replicas={target_replicas}. "
                    f"No scaling mutation needed."
                )
                logger.debug(msg)
                return ActuationResult(
                    success=True,
                    workload_name=dep_name,
                    namespace=ns,
                    target_node=",".join(target_nodes),
                    mechanism="policy-actuation-noop",
                    dry_run=False,
                    message=msg,
                )

        # Descheduler: When scaling down, identify and destroy the pod on the worst node
        desched_result = None
        if scale_direction == "DOWN" and curr_replicas > target_replicas:
            desched_result = self.deschedule_worst_pod(
                deployment_name=dep_name,
                namespace=ns,
                node_scores=node_scores,
                target_nodes=target_nodes,
                deschedule_nodes=deschedule_nodes,
            )

        # Scale spec.replicas
        patch_body: dict[str, Any] = {
            "spec": {
                "replicas": target_replicas,
            }
        }

        # Configure node placement so Kubernetes schedules pods specifically onto target_nodes
        # (e.g. ['gnb-2', 'gnb-3']) and prevents scheduling on non-target nodes (like core-5g).
        # We apply this during scale UP when expanding to multi-node replicas, and only if the template does not already match.
        if target_nodes and not template_matches_target and scale_direction == "UP" and target_replicas > 1:
            template_spec: dict[str, Any] = {
                "nodeSelector": {
                    "hardware-type": "gpu",
                },
                "affinity": {
                    "nodeAffinity": {
                        "preferredDuringSchedulingIgnoredDuringExecution": None,
                        "requiredDuringSchedulingIgnoredDuringExecution": {
                            "nodeSelectorTerms": [
                                {
                                    "matchExpressions": [
                                        {
                                            "key": "kubernetes.io/hostname",
                                            "operator": "In",
                                            "values": target_nodes,
                                        }
                                    ]
                                }
                            ]
                        }
                    },
                    "podAntiAffinity": {
                        "requiredDuringSchedulingIgnoredDuringExecution": [
                            {
                                "labelSelector": {
                                    "matchExpressions": [
                                        {
                                            "key": "app",
                                            "operator": "In",
                                            "values": [dep_name],
                                        }
                                    ]
                                },
                                "topologyKey": "kubernetes.io/hostname",
                            }
                        ]
                    },
                },
            }
            if has_hostname_pin:
                template_spec["nodeSelector"][self._settings.node_selector_key] = None
                if "site" in current_selector:
                    template_spec["nodeSelector"]["site"] = None
            patch_body["spec"]["template"] = {"spec": template_spec}
        elif has_hostname_pin or has_restrictive_node_affinity:
            template_spec = {}
            if has_hostname_pin:
                template_spec["nodeSelector"] = {
                    "hardware-type": "gpu",
                    self._settings.node_selector_key: None,
                }
                if "site" in current_selector:
                    template_spec["nodeSelector"]["site"] = None
            if has_restrictive_node_affinity:
                template_spec["affinity"] = {
                    "nodeAffinity": {
                        "requiredDuringSchedulingIgnoredDuringExecution": None,
                    }
                }
            patch_body["spec"]["template"] = {"spec": template_spec}

        try:
            self._apps_v1.patch_namespaced_deployment(
                name=dep_name,
                namespace=ns,
                body=patch_body,
            )
            desched_suffix = f" | {desched_result.message}" if desched_result and desched_result.success else ""
            msg = (
                f"Actuated '{ns}/{dep_name}' -> replicas={target_replicas} "
                f"(direction={scale_direction}), nodes={target_nodes}{desched_suffix}"
            )
            logger.info(msg)
            return ActuationResult(
                success=True,
                workload_name=dep_name,
                namespace=ns,
                target_node=",".join(target_nodes),
                mechanism="policy-actuation",
                dry_run=False,
                message=msg,
            )
        except ApiException as exc:
            msg = f"Failed patching Deployment '{ns}/{dep_name}': status={exc.status}, reason={exc.reason}"
            logger.error(msg)
            return ActuationResult(
                success=False,
                workload_name=dep_name,
                namespace=ns,
                target_node=",".join(target_nodes),
                mechanism="policy-actuation",
                dry_run=False,
                message=msg,
            )


