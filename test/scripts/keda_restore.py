#!/usr/bin/env python3
"""Capture and one-shot recreate a KEDA ScaledObject after verified drain.

This is not a fencing protocol: independently stop and keep stopped all other
writers, including the Python controller and any GitOps or human actor. Cluster
reads are non-atomic. The journal lock protects only cooperating local writers.
A CREATE error, timeout, crash, or failed post-create check is never retried;
the durable capture-adjacent intent must be retained and investigated. Server
admission/defaulting that changes the captured spec or metadata is an error,
even though the newly created object may already be active. No cleanup is done.
Owner references, finalizers other than KEDA's generated finalizer, and
unrecognized metadata cannot be safely recreated. Paths and their parent
directories must be private, durable and not renamed or aliased.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import keda_ownership as ownership
import ramp_cross_host
import ramp_rollback


class RestoreError(RuntimeError):
    pass


def _exclusive(path, value):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _manifest(obj, namespace, name):
    if not isinstance(obj, dict) or obj.get('apiVersion') != 'keda.sh/v1alpha1' or obj.get('kind') != 'ScaledObject':
        raise RestoreError('unexpected ScaledObject API identity')
    if set(obj) - {'apiVersion', 'kind', 'metadata', 'spec', 'status'}:
        raise RestoreError('unsupported ScaledObject fields')
    meta = ownership._identity(obj, 'ScaledObject')
    allowed = {'name', 'namespace', 'uid', 'resourceVersion', 'generation', 'creationTimestamp',
               'managedFields', 'labels', 'annotations', 'ownerReferences', 'finalizers',
               'deletionTimestamp', 'deletionGracePeriodSeconds'}
    finalizers = meta.get('finalizers', [])
    if (set(meta) - allowed or meta.get('name') != name or meta.get('namespace') != namespace
            or meta.get('ownerReferences') or not isinstance(finalizers, list)
            or len(finalizers) > 1 or any(item != 'finalizer.keda.sh' for item in finalizers)
            or meta.get('deletionTimestamp') or meta.get('deletionGracePeriodSeconds') is not None):
        raise RestoreError('unsupported or terminating ScaledObject metadata, owners or finalizers')
    if not isinstance(obj.get('spec'), dict):
        raise RestoreError('invalid ScaledObject spec')
    result_meta = {'name': name, 'namespace': namespace}
    for key in ('labels', 'annotations'):
        if key in meta:
            value = meta[key]
            if not isinstance(value, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in value.items()):
                raise RestoreError('invalid ScaledObject labels or annotations')
            # Empty metadata maps are often omitted by the API and have no entries to preserve.
            if value:
                result_meta[key] = value
    return {'apiVersion': obj['apiVersion'], 'kind': obj['kind'], 'metadata': result_meta, 'spec': obj['spec']}


def _one(items, name):
    found = [obj for obj in items if ownership._identity(obj, 'resource')['name'] == name]
    if len(found) != 1:
        raise RestoreError(f'expected exactly one {name}')
    return found[0]


def capture(context, namespace, deployment, scaled_object, path, timeout=30):
    """Write an exclusive capture; return its SHA-256 for independent pinning."""
    ownership._validate(context, namespace, deployment, scaled_object, timeout)
    path = Path(path)
    if not path.is_absolute():
        raise ValueError('capture path must be absolute')
    end = time.monotonic() + timeout
    before = ownership._snapshot(context, namespace, deployment, scaled_object, end)
    if (before['issues'] or not before['scaled_object'] or len(before['hpas']) != 1
            or not before['hpas'][0]['owned_by_campaign'] or not before['hpas'][0]['targets_deployment']):
        raise RestoreError('original ScaledObject and sole owned HPA not verified')
    obj = _one(ownership._objects(context, namespace, 'scaledobjects.keda.sh', end), scaled_object)
    meta = ownership._identity(obj, 'ScaledObject')
    if (meta['uid'] != before['scaled_object']['uid'] or
            meta['resourceVersion'] != before['scaled_object']['resourceVersion'] or
            not ownership._is_target(obj, 'ScaledObject', deployment)):
        raise RestoreError('ScaledObject changed during capture')
    manifest = _manifest(obj, namespace, scaled_object)
    value = {'version': 1, 'context': context, 'namespace': namespace, 'deployment': deployment,
             'original_uid': meta['uid'], 'original_resource_version': meta['resourceVersion'],
             'hpa_names': sorted(set(before['generated_hpa_names']) | {before['hpas'][0]['name']}),
             'original_hpa_name': before['hpas'][0]['name'], 'manifest': manifest}
    _exclusive(path, value)
    return {'capture': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'uid': meta['uid'], 'resource_version': meta['resourceVersion']}


def _drain(evidence):
    if (not isinstance(evidence, dict) or evidence.get('state') not in ('completed', 'failed')
            or evidence.get('drain_verified') is not True
            or not isinstance(evidence.get('drain_snapshots'), dict)
            or not ramp_cross_host.drained(evidence['drain_snapshots'])):
        raise RestoreError('cross-host drain is not verified')
    for role, snapshot in evidence['drain_snapshots'].items():
        for key in ('monitor', 'worker'):
            item = snapshot.get(key)
            if (not isinstance(item, dict) or item.get('condition') != evidence.get('condition')
                    or item.get('role') != role or item.get('deadline') != evidence.get('deadline')):
                raise RestoreError('drain evidence does not match coordinator intent')


def _ready(obj, condition):
    status = obj.get('status')
    conditions = status.get('conditions') if isinstance(status, dict) else None
    return (isinstance(conditions, list) and
            sum(isinstance(c, dict) and c.get('type') == condition and c.get('status') == 'True'
                for c in conditions) == 1 and
            sum(isinstance(c, dict) and c.get('type') == condition for c in conditions) == 1)


def restore(capture_path, capture_sha256, deployment_capture_path, deployment_capture_sha256,
            coordinator_path, coordinator_sha256, journal_path, timeout=120):
    """Attempt a single create after pinned drain and live Deployment verification."""
    paths = [Path(p) for p in (capture_path, deployment_capture_path, coordinator_path, journal_path)]
    if not all(p.is_absolute() for p in paths):
        raise ValueError('absolute paths required')
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('positive finite timeout required')
    capture_path, deployment_capture_path, coordinator_path, journal_path = paths
    end = time.monotonic() + timeout
    captured = ramp_rollback._read_pinned(capture_path, capture_sha256)
    dep = ramp_rollback._read_pinned(deployment_capture_path, deployment_capture_sha256)
    _drain(ramp_rollback._read_pinned(coordinator_path, coordinator_sha256))
    if not isinstance(captured, dict) or set(captured) != {'version', 'context', 'namespace', 'deployment', 'original_uid', 'original_resource_version', 'hpa_names', 'original_hpa_name', 'manifest'} or captured['version'] != 1:
        raise RestoreError('invalid ScaledObject capture')
    context, namespace, deployment = (captured[k] for k in ('context', 'namespace', 'deployment'))
    manifest = captured['manifest']
    if not isinstance(manifest, dict) or not isinstance(manifest.get('metadata'), dict):
        raise RestoreError('invalid captured manifest')
    name = manifest['metadata'].get('name')
    ownership._validate(context, namespace, deployment, name, timeout)
    if (not isinstance(captured['original_uid'], str) or not captured['original_uid']
            or not isinstance(captured['original_resource_version'], str) or not captured['original_resource_version']
            or not isinstance(captured['hpa_names'], list) or not captured['hpa_names']
            or any(not isinstance(n, str) or not n for n in captured['hpa_names'])
            or captured['original_hpa_name'] not in captured['hpa_names']):
        raise RestoreError('invalid captured identity')
    synthetic = dict(manifest, metadata=dict(manifest['metadata'], uid=captured['original_uid'],
                                             resourceVersion=captured['original_resource_version']))
    if _manifest(synthetic, namespace, name) != manifest or not ownership._is_target(manifest, 'ScaledObject', deployment):
        raise RestoreError('captured manifest is not safely recreatable')
    if (not isinstance(dep, dict) or set(dep) != {'context', 'uid', 'snapshot_sha256', 'snapshot_path', 'pre_run_spec'}
            or dep['context'] != context or not isinstance(dep['uid'], str) or not dep['uid']
            or not isinstance(dep['snapshot_path'], str) or not Path(dep['snapshot_path']).is_absolute()
            or not isinstance(dep['pre_run_spec'], dict)):
        raise RestoreError('invalid Deployment capture')
    snap = ramp_rollback._read_pinned(Path(dep['snapshot_path']), dep['snapshot_sha256'])
    if (not isinstance(snap, dict) or snap.get('kind') != 'Deployment' or
            not isinstance(snap.get('metadata'), dict) or snap['metadata'].get('name') != deployment or
            snap['metadata'].get('namespace') != namespace or snap['metadata'].get('uid') != dep['uid'] or
            snap.get('spec') != dep['pre_run_spec']):
        raise RestoreError('Deployment snapshot mismatch')
    lock = os.open(str(journal_path) + '.lock', os.O_RDWR | os.O_NOFOLLOW)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fd = os.open(journal_path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd) as stream:
            journal = json.load(stream)
        if (not isinstance(journal, dict) or journal.get('version') != 1 or journal.get('state') != 'committed'
                or journal.get('namespace') != namespace or journal.get('name') != deployment
                or journal.get('uid') != dep['uid'] or journal.get('initial_spec') != dep['pre_run_spec']):
            raise RestoreError('controller journal is not committed or does not match Deployment capture')
        current = ownership._kubectl(context, end, ['-n', namespace, 'get', 'deployment', deployment, '-o', 'json'])
        if (not isinstance(current, dict) or not isinstance(current.get('metadata'), dict)
                or current['metadata'].get('uid') != dep['uid'] or current.get('spec') != dep['pre_run_spec']
                or current['metadata'].get('deletionTimestamp')):
            raise RestoreError('live Deployment identity or spec is not restored')
        before = ownership._snapshot(context, namespace, deployment, name, end,
                                     expected_hpa=captured['hpa_names'], owner_uid=captured['original_uid'])
        if not before['python_safe']:
            raise RestoreError('ScaledObject or HPA writer remains or ownership is unknown')
        # This permanent reservation precedes CREATE, including all ambiguous outcomes.
        _exclusive(capture_path.with_name(capture_path.name + '.restore-once'),
                   {'capture_sha256': capture_sha256, 'state': 'create_may_have_been_attempted', 'started': time.time()})
        try:
            # Normal kubectl create rewrites the saved apply annotation; send the
            # captured manifest unchanged to the namespaced API collection.
            resource = f'/apis/keda.sh/v1alpha1/namespaces/{namespace}/scaledobjects'
            created = ownership._kubectl(context, end, ['create', '--raw', resource, '-f', '-'],
                                         body=json.dumps(manifest))
        except Exception as exc:
            raise RestoreError(f'CREATE outcome unknown or conflict; never retry automatically: {exc}') from exc
        meta = ownership._identity(created, 'created ScaledObject')
        uid = meta['uid']
        if uid == captured['original_uid'] or _manifest(created, namespace, name) != manifest:
            raise RestoreError('CREATE accepted but identity or preserved fields differ; investigate active object')
        while True:
            snapshot = ownership._snapshot(context, namespace, deployment, name, end,
                                           expected_hpa=captured['hpa_names'], owner_uid=uid)
            scaler = snapshot['scaled_object']
            if snapshot['issues'] or not scaler or scaler['uid'] != uid:
                raise RestoreError('created ScaledObject or HPA ownership changed')
            obj = _one(ownership._objects(context, namespace, 'scaledobjects.keda.sh', end), name)
            if ownership._identity(obj, 'ScaledObject')['uid'] != uid or _manifest(obj, namespace, name) != manifest:
                raise RestoreError('created ScaledObject changed or cannot be recreated exactly')
            hpas = snapshot['hpas']
            if len(hpas) == 1 and hpas[0]['owned_by_campaign'] and hpas[0]['targets_deployment'] and _ready(obj, 'Ready'):
                hpa = _one(ownership._objects(context, namespace, 'horizontalpodautoscalers.autoscaling', end), hpas[0]['name'])
                hm = ownership._identity(hpa, 'HPA')
                owners = hm.get('ownerReferences', [])
                if (hm['uid'] != hpas[0]['uid'] or hm['name'] != captured['original_hpa_name'] or hm.get('deletionTimestamp') or
                        not isinstance(owners, list) or len(owners) != 1 or
                        not isinstance(owners[0], dict) or owners[0].get('uid') != uid or owners[0].get('name') != name or
                        owners[0].get('kind') != 'ScaledObject' or
                        owners[0].get('apiVersion') != 'keda.sh/v1alpha1' or owners[0].get('controller') is not True or
                        not ownership._is_target(hpa, 'HPA', deployment)):
                    raise RestoreError('HPA identity, owner or target mismatch')
                if _ready(hpa, 'AbleToScale') and _ready(hpa, 'ScalingActive'):
                    return {'state': 'verified', 'scaled_object_uid': uid, 'hpa_uid': hm['uid'], 'hpa_name': hm['name']}
            remaining = end - time.monotonic()
            if remaining <= 0:
                raise RestoreError('CREATE accepted but readiness unverified before deadline')
            time.sleep(min(1, remaining))
    finally:
        os.close(lock)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    c = sub.add_parser('capture')
    for arg in ('context', 'namespace', 'deployment', 'scaled-object', 'path'):
        c.add_argument('--' + arg, required=True)
    r = sub.add_parser('restore')
    for arg in ('capture-path', 'capture-sha256', 'deployment-capture-path', 'deployment-capture-sha256',
                'coordinator-path', 'coordinator-sha256', 'journal-path'):
        r.add_argument('--' + arg, required=True)
    for command in (c, r):
        command.add_argument('--timeout', type=float, default=120)
    args = vars(parser.parse_args(argv))
    command = args.pop('command')
    try:
        result = capture(**args) if command == 'capture' else restore(**args)
        print(json.dumps(result, sort_keys=True))
        return 0
    except Exception as exc:
        print(f'KEDA {command} unverified: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
