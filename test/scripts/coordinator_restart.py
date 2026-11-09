#!/usr/bin/env python3
"""Fail-closed, journaled restart of services/lmcache-coordinator only.

CLI: COMMAND --context CONTEXT --journal ABSOLUTE_PATH --deadline SECONDS,
where COMMAND is capture, restart, restore or status and deadline is a positive
finite per-invocation time budget in seconds. Capture creates a new exclusive
journal; subsequent commands use that same path and context. Output is JSON.

A pending operation has an unknown outcome and is never retried automatically.
Inspect the cluster and journal manually; this tool intentionally provides no
reconciliation or override. A journal is not a cluster-wide lock. Concurrent
writers, including an HPA changing spec.replicas, can block restart or restore.
Keep the journal and its parent directory on durable storage and protected from
modification; deleting or editing it defeats its safety guarantees.
"""

import argparse
import copy
import fcntl
import json
import math
import os
import stat
import subprocess
import sys
import time

NAMESPACE = "services"
DEPLOYMENT = "lmcache-coordinator"
ANNOTATION = "kubectl.kubernetes.io/restartedAt"
POINTER = "/spec/template/metadata/annotations/kubectl.kubernetes.io~1restartedAt"


class RestartError(RuntimeError):
    pass


def _validate(context, journal, seconds):
    if not isinstance(context, str) or not context.strip() or context.startswith("-"):
        raise ValueError("an explicit Kubernetes context is required")
    if not isinstance(journal, str) or not os.path.isabs(journal) or not os.path.basename(journal):
        raise ValueError("journal must be an absolute file path")
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("deadline must be positive finite seconds")


def _kubectl(context, deadline, args, mutation=False):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise RestartError("deadline expired; " + ("mutation outcome unknown" if mutation else "state unknown"))
    command = ["kubectl", "--context", context, f"--request-timeout={remaining:.3f}s",
               "-n", NAMESPACE, *args]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=remaining, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RestartError(f"{'mutation outcome unknown' if mutation else 'state unknown'}: {exc}") from exc
    if result.returncode:
        raise RestartError(f"{'mutation outcome unknown' if mutation else 'state unknown'}: "
                           f"{result.stderr.strip() or 'kubectl failed'}")
    try:
        obj = json.loads(result.stdout)
    except ValueError as exc:
        raise RestartError("invalid kubectl JSON; " + ("mutation outcome unknown" if mutation else "state unknown")) from exc
    if not isinstance(obj, dict):
        raise RestartError("invalid kubectl response")
    return obj


def _deployment(context, deadline):
    obj = _kubectl(context, deadline, ["get", "deployment", DEPLOYMENT, "-o", "json"])
    meta, spec = obj.get("metadata"), obj.get("spec")
    if (not isinstance(meta, dict) or meta.get("name") != DEPLOYMENT or
            meta.get("namespace") != NAMESPACE or meta.get("deletionTimestamp") or
            not all(isinstance(meta.get(k), str) and meta[k] for k in ("uid", "resourceVersion")) or
            not isinstance(spec, dict)):
        raise RestartError("invalid or terminating Deployment; state unknown")
    return obj


def _annotation_spec(spec, value):
    result = copy.deepcopy(spec)
    template = result.get("template")
    meta = template.get("metadata") if isinstance(template, dict) else None
    if not isinstance(meta, dict):
        raise RestartError("Deployment template metadata is missing or invalid")
    annotations = meta.get("annotations", {})
    if not isinstance(annotations, dict):
        raise RestartError("Deployment template annotations are invalid")
    meta.setdefault("annotations", {})[ANNOTATION] = value
    return result


def _append(file, record):
    data = (json.dumps(record, separators=(",", ":"), sort_keys=True) + "\n").encode()
    file.seek(0, os.SEEK_END)
    if file.write(data) != len(data):
        raise RestartError("short journal write; manual investigation required")
    file.flush()
    os.fsync(file.fileno())


def _open(path, create=False):
    flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    if create:
        flags |= os.O_CREAT | os.O_EXCL
    fd = os.open(path, flags, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise RestartError("journal is not a regular file")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return os.fdopen(fd, "r+b", buffering=0)
    except BaseException:
        os.close(fd)
        raise


def _records(file, context):
    file.seek(0)
    raw = file.read()
    if not raw or not raw.endswith(b"\n"):
        raise RestartError("journal incomplete or corrupt; manual investigation required")
    try:
        records = [json.loads(line) for line in raw.splitlines()]
        first = records[0]
        if (not isinstance(first, dict) or first.get("state") != "captured" or
                first.get("version") != 1 or first.get("context") != context or
                first.get("namespace") != NAMESPACE or first.get("deployment") != DEPLOYMENT or
                not isinstance(first.get("uid"), str) or not first["uid"] or
                not isinstance(first.get("resourceVersion"), str) or not first["resourceVersion"] or
                not isinstance(first.get("spec"), dict) or not isinstance(first.get("restart_value"), str) or
                not first["restart_value"]):
            raise ValueError("invalid capture")
        expected = ["captured", "restart_pending", "restarted", "restore_pending", "restored"]
        if len(records) > len(expected) or any(not isinstance(r, dict) or r.get("state") != expected[i]
                                               for i, r in enumerate(records)):
            raise ValueError("invalid state sequence")
        _annotation_spec(first["spec"], first["restart_value"])
    except (ValueError, TypeError, KeyError, IndexError, RestartError) as exc:
        raise RestartError("journal invalid or context mismatch; manual investigation required") from exc
    return records


def _patch(context, deadline, uid, rv, spec, operation):
    patch = [{"op": "test", "path": "/metadata/uid", "value": uid},
             {"op": "test", "path": "/metadata/resourceVersion", "value": rv},
             {"op": "test", "path": "/spec", "value": spec}, operation]
    return _kubectl(context, deadline, ["patch", "deployment", DEPLOYMENT, "--type=json",
                                       "-p", json.dumps(patch, separators=(",", ":")), "-o", "json"], True)


def _wait(context, deadline, uid, spec):
    while True:
        obj = _deployment(context, deadline)
        meta = obj["metadata"]
        if meta["uid"] != uid or obj["spec"] != spec:
            raise RestartError("Deployment identity or spec changed; operation remains pending")
        generation = meta.get("generation")
        status = obj.get("status")
        replicas = spec.get("replicas", 1)
        if (isinstance(generation, int) and not isinstance(generation, bool) and
                isinstance(replicas, int) and not isinstance(replicas, bool) and replicas >= 0 and
                isinstance(status, dict) and isinstance(status.get("observedGeneration"), int) and
                status["observedGeneration"] >= generation and
                status.get("updatedReplicas", 0) == replicas and
                status.get("replicas", 0) == replicas and
                status.get("readyReplicas", 0) == replicas and
                status.get("availableReplicas", 0) == replicas and
                status.get("unavailableReplicas", 0) == 0):
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RestartError("rollout unverified; operation remains pending")
        time.sleep(min(1, remaining))


def run(command, context, journal, seconds):
    _validate(context, journal, seconds)
    deadline = time.monotonic() + seconds
    if command == "capture":
        obj = _deployment(context, deadline)
        now = time.time_ns()
        value = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(now // 1_000_000_000))
        value += f".{now % 1_000_000_000:09d}Z"
        _annotation_spec(obj["spec"], value)
        record = {"state": "captured", "version": 1, "context": context,
                  "namespace": NAMESPACE, "deployment": DEPLOYMENT,
                  "uid": obj["metadata"]["uid"], "resourceVersion": obj["metadata"]["resourceVersion"],
                  "spec": obj["spec"], "restart_value": value}
        with _open(journal, create=True) as file:
            _append(file, record)
            directory = os.open(os.path.dirname(journal), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        return {"state": "captured", "journal": journal, "uid": record["uid"],
                "resourceVersion": record["resourceVersion"]}
    with _open(journal) as file:
        records = _records(file, context)
        first, state = records[0], records[-1]["state"]
        if command == "status":
            return {"state": state, "journal": journal, "context": context,
                    "uid": first["uid"], "resourceVersion": first["resourceVersion"]}
        required = "captured" if command == "restart" else "restarted"
        if state != required:
            raise RestartError(f"cannot {command} from {state}; pending outcomes require manual investigation")
        original = first["spec"]
        restarted = _annotation_spec(original, first["restart_value"])
        if restarted == original:
            raise RestartError("restart annotation is unchanged; no mutation attempted")
        before, after = (original, restarted) if command == "restart" else (restarted, original)
        obj = _deployment(context, deadline)
        meta = obj["metadata"]
        if meta["uid"] != first["uid"] or obj["spec"] != before:
            raise RestartError("Deployment UID or spec differs from journal; no mutation attempted")
        if command == "restart" and meta["resourceVersion"] != first["resourceVersion"]:
            raise RestartError("Deployment resourceVersion changed since capture; no mutation attempted")
        annotations = original["template"]["metadata"].get("annotations")
        if command == "restart":
            operation = ({"op": "add", "path": "/spec/template/metadata/annotations",
                          "value": {ANNOTATION: first["restart_value"]}} if annotations is None else
                         {"op": "add", "path": POINTER, "value": first["restart_value"]})
        elif annotations is None:
            operation = {"op": "remove", "path": "/spec/template/metadata/annotations"}
        elif ANNOTATION in annotations:
            operation = {"op": "replace", "path": POINTER, "value": annotations[ANNOTATION]}
        else:
            operation = {"op": "remove", "path": POINTER}
        directory = os.open(os.path.dirname(journal), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        _append(file, {"state": command + "_pending"})
        _patch(context, deadline, first["uid"], meta["resourceVersion"], before, operation)
        _wait(context, deadline, first["uid"], after)
        final = "restarted" if command == "restart" else "restored"
        _append(file, {"state": final})
        return {"state": final, "journal": journal, "uid": first["uid"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("capture", "restart", "restore", "status"))
    parser.add_argument("--context", required=True)
    parser.add_argument("--journal", required=True, help="absolute unique durable journal path")
    parser.add_argument("--deadline", required=True, type=float, help="per-command deadline in seconds")
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.command, args.context, args.journal, args.deadline), sort_keys=True))
    except (RestartError, ValueError, OSError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
