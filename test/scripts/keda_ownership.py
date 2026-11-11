#!/usr/bin/env python3
"""Inspect KEDA ownership and perform a preconditioned handoff to Python.

API: status(context, namespace, deployment, scaled_object, timeout=10) returns a
JSON-serializable snapshot. handoff(..., uid, resource_version, timeout=120)
deletes exactly that previously observed ScaledObject, then waits for both it
and all HPAs targeting the Deployment to disappear. Both functions raise
OwnershipError on an unsafe or unknown outcome. The CLI prints JSON and exits
nonzero for unsafe/unknown outcomes. A successful status is not itself an
exclusive lock; consult its python_safe and issues fields.

These checks are point-in-time observations, not a lock or a fencing protocol:
other actors must already be stopped and remain stopped throughout startup and
operation. Lists are not an atomic multi-resource snapshot. They cannot detect
manual patches, other replica writers, or an HPA that targets an intermediary
resource. Check those independently. Deletion does not restore replicas. A failed
or timed-out DELETE has an unknown outcome and must be investigated, never
blindly retried. This module does not start Python or modify anything else.
"""

import argparse
import json
import math
import re
import subprocess
import sys
import time


class OwnershipError(RuntimeError):
    """Unsafe state or an operation whose outcome could not be established."""


_NAME = re.compile(r"^[a-z0-9](?:[-a-z0-9.]*[a-z0-9])?$")

def _resolve_kubeconfig():
    try:
        from pathlib import Path
        repo = Path(__file__).resolve().parents[2]
        controller_path = str(repo / "controller")
        if controller_path not in sys.path:
            sys.path.insert(0, controller_path)
        from config.settings import KubernetesSettings
        path = KubernetesSettings().kubeconfig_path
        if path:
            return path
    except Exception:
        pass
    import os
    from pathlib import Path
    return os.environ.get("KUBECONFIG") or ("/etc/rancher/k3s/k3s.yaml" if Path("/etc/rancher/k3s/k3s.yaml").exists() else None)


def _validate(context, namespace, deployment, scaled_object, timeout):
    if not isinstance(context, str) or not context.strip() or context.startswith("-"):
        raise ValueError("an explicit Kubernetes context is required")
    for name, value in (("namespace", namespace), ("deployment", deployment),
                        ("scaled object", scaled_object)):
        if not isinstance(value, str) or len(value) > 253 or not _NAME.fullmatch(value) or ".." in value:
            raise ValueError(f"invalid {name} name")
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive finite number of seconds")


def _kubectl(context, deadline, args, body=None, deleting=False):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise OwnershipError("deadline expired; outcome unknown" if deleting else "deadline expired; state unknown")
    command = ["kubectl", "--context", context, f"--request-timeout={remaining:.3f}s", *args]
    try:
        result = subprocess.run(command, input=body, text=True, capture_output=True,
                                timeout=remaining, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        outcome = "DELETE outcome unknown; inspect cluster before any retry" if deleting else "cluster state unknown"
        raise OwnershipError(f"{outcome}: {exc}") from exc
    if result.returncode:
        outcome = "DELETE outcome unknown; inspect cluster before any retry" if deleting else "cluster state unknown"
        raise OwnershipError(f"{outcome}: kubectl: {result.stderr.strip() or 'command failed'}")
    try:
        return json.loads(result.stdout)
    except (ValueError, TypeError) as exc:
        outcome = "DELETE outcome unknown; inspect cluster before any retry" if deleting else "cluster state unknown"
        raise OwnershipError(f"{outcome}: invalid kubectl JSON response") from exc


def _objects(context, namespace, resource, deadline):
    result = _kubectl(context, deadline, ["-n", namespace, "get", resource, "-o", "json"])
    if not isinstance(result, dict) or not isinstance(result.get("items"), list):
        raise OwnershipError(f"cluster state unknown: invalid {resource} list")
    return result["items"]


def _identity(obj, resource):
    if not isinstance(obj, dict) or not isinstance(obj.get("metadata"), dict):
        raise OwnershipError(f"cluster state unknown: invalid {resource} metadata")
    metadata = obj["metadata"]
    if not all(isinstance(metadata.get(k), str) and metadata[k] for k in ("name", "uid", "resourceVersion")):
        raise OwnershipError(f"cluster state unknown: missing {resource} identity")
    return metadata


def _target(obj, resource):
    spec = obj.get("spec")
    ref = spec.get("scaleTargetRef") if isinstance(spec, dict) else None
    if not isinstance(ref, dict) or not isinstance(ref.get("name"), str) or not ref["name"]:
        raise OwnershipError(f"cluster state unknown: invalid {resource} scale target")
    # KEDA defaults omitted kind/apiVersion to apps/v1 Deployment.
    kind = ref.get("kind", "Deployment" if resource == "ScaledObject" else None)
    version = ref.get("apiVersion", "apps/v1" if resource == "ScaledObject" else None)
    if not isinstance(kind, str) or not kind or not isinstance(version, str) or not version:
        raise OwnershipError(f"cluster state unknown: invalid {resource} target kind or apiVersion")
    return ref["name"], kind, version


def _is_target(obj, resource, deployment):
    name, kind, version = _target(obj, resource)
    # Match any apps Deployment API version; older versions can target the same object.
    return name == deployment and kind.lower() == "deployment" and version.split("/", 1)[0] in ("apps", "extensions")


def _snapshot(context, namespace, deployment, scaled_object, deadline, expected_hpa=None, owner_uid=None):
    scaled_objects = _objects(context, namespace, "scaledobjects.keda.sh", deadline)
    hpas = _objects(context, namespace, "horizontalpodautoscalers.autoscaling", deadline)
    so_records = [(obj, _identity(obj, "ScaledObject")) for obj in scaled_objects]
    hpa_records = [(obj, _identity(obj, "HPA")) for obj in hpas]
    campaign = [(obj, meta) for obj, meta in so_records if meta["name"] == scaled_object]
    if len(campaign) > 1:
        raise OwnershipError("cluster state unknown: duplicate campaign ScaledObject")
    target_sos = [(obj, meta) for obj, meta in so_records if _is_target(obj, "ScaledObject", deployment)]
    target_hpas = [(obj, meta) for obj, meta in hpa_records if _is_target(obj, "HPA", deployment)]
    issues = []
    hpa_names = {f"keda-hpa-{scaled_object}"}
    if expected_hpa:
        hpa_names.update(expected_hpa)
    campaign_uid = owner_uid
    campaign_info = None
    if campaign:
        obj, meta = campaign[0]
        campaign_uid = meta["uid"]
        campaign_info = {key: meta.get(key) for key in ("name", "uid", "resourceVersion", "deletionTimestamp")}
        if not _is_target(obj, "ScaledObject", deployment):
            issues.append("named campaign ScaledObject does not target the requested Deployment")
        if meta.get("deletionTimestamp"):
            issues.append("campaign ScaledObject is already terminating")
        spec = obj.get("spec", {})
        advanced = spec.get("advanced") or {}
        config = advanced.get("horizontalPodAutoscalerConfig") or {} if isinstance(advanced, dict) else None
        if not isinstance(config, dict):
            raise OwnershipError("cluster state unknown: invalid HPA configuration")
        hpa_name = config.get("name")
        status = obj.get("status") or {}
        if not isinstance(status, dict):
            raise OwnershipError("cluster state unknown: invalid ScaledObject status")
        for value in (hpa_name, status.get("hpaName")):
            if value is not None:
                if not isinstance(value, str) or not value:
                    raise OwnershipError("cluster state unknown: invalid generated HPA name")
                hpa_names.add(value)
    foreign_sos = [meta["name"] for _, meta in target_sos if meta["name"] != scaled_object]
    if foreign_sos:
        issues.append("foreign ScaledObjects target the Deployment: " + ", ".join(foreign_sos))
    relevant_hpas = []
    foreign_hpas = []
    for obj, meta in hpa_records:
        targeted = _is_target(obj, "HPA", deployment)
        owners = meta.get("ownerReferences", [])
        if not isinstance(owners, list) or any(not isinstance(owner, dict) for owner in owners):
            raise OwnershipError("cluster state unknown: invalid HPA owner references")
        owned = bool(campaign_uid and any(owner.get("uid") == campaign_uid and
                     owner.get("kind") == "ScaledObject" and
                     isinstance(owner.get("apiVersion"), str) and
                     owner["apiVersion"].split("/")[0] == "keda.sh"
                     for owner in owners))
        if not targeted and meta["name"] not in hpa_names and not owned:
            continue
        relevant_hpas.append({"name": meta["name"], "uid": meta["uid"], "targets_deployment": targeted,
                              "owned_by_campaign": owned})
        if not owned or not targeted:
            foreign_hpas.append(meta["name"])
    if foreign_hpas:
        issues.append("foreign or mismatched HPAs: " + ", ".join(foreign_hpas))
    if len(target_sos) > 1:
        issues.append("multiple ScaledObjects target the Deployment")
    if len(target_hpas) > 1:
        issues.append("multiple HPAs target the Deployment")
    return {"context": context, "namespace": namespace, "deployment": deployment,
            "scaled_object": campaign_info, "target_scaled_objects": [meta["name"] for _, meta in target_sos],
            "hpas": relevant_hpas, "generated_hpa_names": sorted(hpa_names), "issues": issues,
            "python_safe": not campaign and not target_sos and not relevant_hpas and not issues}


def status(context, namespace, deployment, scaled_object, timeout=10):
    """Return a read-only ownership snapshot; python_safe is a point-in-time gate."""
    _validate(context, namespace, deployment, scaled_object, timeout)
    return _snapshot(context, namespace, deployment, scaled_object, time.monotonic() + timeout)


def _delete_scaled_object(context, namespace, scaled_object, uid, resource_version, deadline):
    """Send DeleteOptions in the API DELETE body; any error has unknown outcome."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise OwnershipError("deadline expired before DELETE; no mutation attempted")
    try:
        from kubernetes import client, config
        cfg = _resolve_kubeconfig()
        if cfg:
            config.load_kube_config(config_file=cfg, context=context)
        else:
            config.load_kube_config(context=context)
        api = client.CustomObjectsApi()
        options = client.V1DeleteOptions(
            preconditions=client.V1Preconditions(uid=uid, resource_version=resource_version)
        )
        return api.delete_namespaced_custom_object(
            group="keda.sh", version="v1alpha1", namespace=namespace,
            plural="scaledobjects", name=scaled_object, body=options,
            _request_timeout=remaining,
        )
    except Exception as exc:
        raise OwnershipError(
            f"DELETE outcome unknown; inspect cluster before any retry: {exc}"
        ) from exc


def handoff(context, namespace, deployment, scaled_object, uid, resource_version, timeout=120):
    """Delete the named, observed ScaledObject with UID/RV preconditions and wait.

    Supply UID and resourceVersion from a prior independently reviewed status.
    No DELETE is attempted when preflight detects an ownership conflict. A failed
    DELETE is never retried; the caller must investigate its unknown outcome.
    """
    _validate(context, namespace, deployment, scaled_object, timeout)
    if not isinstance(uid, str) or not uid or not isinstance(resource_version, str) or not resource_version:
        raise ValueError("the observed UID and resourceVersion are required")
    deadline = time.monotonic() + timeout
    before = _snapshot(context, namespace, deployment, scaled_object, deadline)
    obj = before["scaled_object"]
    if before["issues"] or not obj:
        raise OwnershipError("handoff blocked: " + ("; ".join(before["issues"]) or "campaign ScaledObject is absent"))
    if obj["uid"] != uid or obj["resourceVersion"] != resource_version:
        raise OwnershipError("handoff blocked: ScaledObject UID or resourceVersion changed")
    _delete_scaled_object(context, namespace, scaled_object, uid, resource_version, deadline)
    while True:
        try:
            after = _snapshot(context, namespace, deployment, scaled_object, deadline,
                              expected_hpa=before["generated_hpa_names"], owner_uid=uid)
        except OwnershipError as exc:
            raise OwnershipError(f"DELETE accepted but handoff unverified: {exc}") from exc
        current = after["scaled_object"]
        if current and current["uid"] != uid:
            raise OwnershipError("DELETE accepted but campaign ScaledObject was replaced; handoff blocked")
        # A terminating original and its owned HPA are expected during garbage collection.
        conflicts = [issue for issue in after["issues"]
                     if issue != "campaign ScaledObject is already terminating"]
        if conflicts:
            raise OwnershipError("DELETE accepted but handoff blocked: " + "; ".join(conflicts))
        if after["python_safe"]:
            return {"before": before, "after": after, "delete_accepted": True}
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise OwnershipError("DELETE accepted but handoff unverified: deadline expired waiting for ScaledObject/HPA removal")
        time.sleep(min(1.0, remaining))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", required=True)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--deployment", required=True)
    parser.add_argument("--scaled-object", required=True)
    parser.add_argument("--timeout", type=float, default=120)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="read-only ownership snapshot")
    delete = sub.add_parser("handoff", help="preconditioned deletion and HPA disappearance check")
    delete.add_argument("--uid", required=True, help="previously observed ScaledObject UID")
    delete.add_argument("--resource-version", required=True, help="previously observed ScaledObject resourceVersion")
    args = parser.parse_args(argv)
    try:
        kwargs = dict(context=args.context, namespace=args.namespace, deployment=args.deployment,
                      scaled_object=args.scaled_object, timeout=args.timeout)
        result = (status(**kwargs) if args.command == "status" else
                  handoff(**kwargs, uid=args.uid, resource_version=args.resource_version))
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if args.command == "handoff" or not result["issues"] else 1
    except (OwnershipError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
