"""Kubernetes API Orchestrator for workload placement via nodeSelector or spec.nodeName."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
from typing import Any

from kubernetes import client, config
from kubernetes.client.rest import ApiException
import yaml

from config.settings import KubernetesSettings
from engine.models import Workload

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
    ) -> None:
        self._settings = settings or KubernetesSettings()
        self._apps_v1 = apps_v1
        self._core_v1 = core_v1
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
            if len(active_pods) <= 1:
                msg = f"[DESCHEDULER] Skipped: only {len(active_pods)} active pod(s) remaining for '{ns}/{deployment_name}'."
                logger.debug(msg)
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

            def pod_score_key(pod: Any) -> tuple[int, float]:
                node_name = pod.spec.node_name
                # Prefer evicting pods on nodes that are NOT in target_nodes
                not_in_target = 0 if (target_set and node_name not in target_set) else 1
                score = (node_scores or {}).get(node_name, 1.0)
                return (not_in_target, score)

            active_pods.sort(key=pod_score_key)
            worst_pod = active_pods[0]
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
        has_hostname_pin = bool(current_selector.get(self._settings.node_selector_key))

        # Check if nodeAffinity has a restrictive requiredDuringScheduling term that blocks multi-node scaling
        has_restrictive_node_affinity = False
        raw_affinity = getattr(raw_selector, "affinity", None) if raw_selector else None
        raw_node_aff = getattr(raw_affinity, "node_affinity", None) if raw_affinity else None
        req_aff = getattr(raw_node_aff, "required_during_scheduling_ignored_during_execution", None) if raw_node_aff else None
        terms = getattr(req_aff, "node_selector_terms", None) if req_aff else None
        if isinstance(terms, list) and terms and target_replicas > 1:
            for term in terms:
                exprs = getattr(term, "match_expressions", None) or []
                for expr in exprs:
                    if getattr(expr, "key", None) == self._settings.node_selector_key:
                        vals = getattr(expr, "values", None) or []
                        if len(vals) < target_replicas:
                            has_restrictive_node_affinity = True

        if curr_replicas == target_replicas and scale_direction == "NONE":
            # If an explicit single-replica hostname pin exists and target node changed, patch nodeSelector
            if target_replicas == 1 and target_nodes:
                new_target = target_nodes[0]
                curr_target = current_selector.get(self._settings.node_selector_key)
                if curr_target is not None and curr_target != new_target:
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

        # ONLY mutate spec.template if an obsolete single-host hostname pin or restrictive nodeAffinity
        # is still present (to explicitly purge it via null/None).
        # We MUST NOT modify spec.template during normal scaling because changing spec.template
        # triggers a Kubernetes Deployment RollingUpdate, which terminates existing healthy pods mid-traffic!
        if has_hostname_pin or has_restrictive_node_affinity:
            template_spec: dict[str, Any] = {}
            if has_hostname_pin:
                template_spec["nodeSelector"] = {
                    "hardware-type": "gpu",
                    self._settings.node_selector_key: None,
                }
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


