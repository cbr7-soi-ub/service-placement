#!/usr/bin/env python3
"""Admit Deployment pods only after pod-network mobility shaping is journaled.

Run on the controller host with kubectl access, an explicit context, and exclusive
access to both journal paths. The Deployment template must already contain the
services.5g-placement.io/tc-ready readiness gate; this program does not modify
it. It watches by polling, including pods that exist when it starts, and exits
after --duration seconds. It never shapes nodes or UPFs.

This is not an admission webhook: pods without the readiness gate can become
ready before detection, and an actor with pod/status permission can bypass it.
Kubernetes context mappings and Deployment ownership must remain stable during
each reconciliation; this process is not a transactional admission controller.
Start it before creating or scaling pods and keep it running during the entire
experiment. A process failure leaves ungated pods unready, but does not revoke
previously granted conditions. A pending gate patch or an unowned shaping
journal entry has an unknown outcome and requires operator investigation and
recovery; neither is retried automatically. No concurrent writer may modify
the shaping journal, pod gate conditions, or traffic control state. The lock
files only coordinate other instances of this program. The shaping journal is
also needed for the existing mobility_tc.py cleanup procedure.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import mobility_tc

GATE = 'services.5g-placement.io/tc-ready'
DEPLOYMENT = 'vllm-edge-inference'
NAMESPACE = 'services'


def kubectl(context, *args):
    return subprocess.check_output(
        ['kubectl', '--context', context, '-n', NAMESPACE, *args],
        text=True, timeout=30,
    )


def get_json(context, *args):
    return json.loads(kubectl(context, *args, '-o', 'json'))


def controller_uid(obj, kind):
    refs = [ref for ref in obj.get('metadata', {}).get('ownerReferences', [])
            if ref.get('controller') is True and ref.get('kind') == kind
            and ref.get('apiVersion') == 'apps/v1']
    if len(refs) > 1:
        raise RuntimeError(f'multiple {kind} controller references')
    return refs[0].get('uid') if refs else None


def has_gate(spec):
    return any(gate.get('conditionType') == GATE
               for gate in spec.get('readinessGates', []))


def condition(conditions, kind):
    matches = [entry for entry in conditions if entry.get('type') == kind]
    if len(matches) > 1:
        raise RuntimeError(f'duplicate pod condition {kind}')
    return matches[0] if matches else None


def serving_record(path, pod_name, uid, node):
    journal = mobility_tc.read_journal(path)
    matches = [entry for entry in journal['serving']
               if isinstance(entry, dict) and entry.get('pod') == pod_name]
    if len(matches) > 1:
        raise RuntimeError(f'duplicate shaping journal entries for {pod_name}')
    if not matches:
        return None
    entry = matches[0]
    if (entry.get('uid') != uid or entry.get('node') != node
            or entry.get('namespace') != NAMESPACE
            or entry.get('container') != 'vllm-serve'):
        raise RuntimeError(f'shaping journal identity mismatch for {pod_name}')
    if entry.get('owned') is not True:
        raise RuntimeError(f'unknown prior shaping outcome for {pod_name}')
    return entry


def write_gate_journal(path, data):
    # The shaping module's writer performs file and directory fsync around rename.
    mobility_tc.write_journal(path, data)


def reconcile_pod(context, pod, deployment_uid, replica_uids, shaping_path,
                  gate_path, gate_journal):
    meta = pod['metadata']
    if meta.get('deletionTimestamp'):
        return
    name, uid = meta['name'], meta['uid']
    if not has_gate(pod.get('spec', {})):
        # The previous ReplicaSet may still serve during the gated rollout.
        # It is permitted only if it was shaped and journaled before restart.
        node = pod.get('spec', {}).get('nodeName')
        if not node or not serving_record(shaping_path, name, uid, node):
            raise RuntimeError(f'owned pod {name} lacks readiness gate and verified shaping')
        return
    conditions = pod.get('status', {}).get('conditions', [])
    ready = condition(conditions, 'ContainersReady')
    gate = condition(conditions, GATE)
    node = pod.get('spec', {}).get('nodeName')
    previous = gate_journal['pods'].get(uid)
    if previous and (previous.get('name') != name or previous.get('state') != 'complete'):
        raise RuntimeError(f'unknown prior gate outcome for {name}')
    if gate and gate.get('status') == 'True':
        if not previous or not node or not serving_record(shaping_path, name, uid, node):
            raise RuntimeError(f'pod {name} is admitted without verified gate and shaping journals')
        return
    if not ready or ready.get('status') != 'True':
        return
    if node not in mobility_tc.NODE_SUBNETS:
        raise RuntimeError(f'unsupported or missing node for {name}: {node}')
    if not serving_record(shaping_path, name, uid, node):
        mobility_tc.apply_pod_shaping(name, node, NAMESPACE, journal_path=shaping_path)
    if not serving_record(shaping_path, name, uid, node):
        raise RuntimeError(f'shaping not journaled for {name}')

    # Refresh after shaping: a replacement, ownership change, condition update, or
    # concurrent status writer must never be admitted using the earlier snapshot.
    pod = get_json(context, 'get', 'pod', name)
    meta = pod['metadata']
    if (meta.get('uid') != uid or meta.get('deletionTimestamp')
            or controller_uid(pod, 'ReplicaSet') not in replica_uids
            or pod.get('spec', {}).get('nodeName') != node
            or not has_gate(pod.get('spec', {}))):
        raise RuntimeError(f'pod identity or ownership changed for {name}')
    owners = [ref for ref in meta.get('ownerReferences', [])
              if ref.get('controller') is True and ref.get('kind') == 'ReplicaSet'
              and ref.get('apiVersion') == 'apps/v1']
    replica = get_json(context, 'get', 'replicaset', owners[0]['name'])
    deployment = get_json(context, 'get', 'deployment', DEPLOYMENT)
    if (replica['metadata']['uid'] != owners[0]['uid']
            or controller_uid(replica, 'Deployment') != deployment_uid
            or deployment['metadata']['uid'] != deployment_uid
            or not has_gate(deployment.get('spec', {}).get('template', {}).get('spec', {}))):
        raise RuntimeError(f'Deployment ownership changed for {name}')
    conditions = pod.get('status', {}).get('conditions', [])
    ready = condition(conditions, 'ContainersReady')
    gate = condition(conditions, GATE)
    if not ready or ready.get('status') != 'True':
        raise RuntimeError(f'containers became unready for {name}')
    if gate and gate.get('status') == 'True':
        raise RuntimeError(f'gate was concurrently admitted for {name}')
    if not serving_record(shaping_path, name, uid, node):
        raise RuntimeError(f'shaping journal lost for {name}')
    new_condition = {
        'type': GATE, 'status': 'True',
        'lastTransitionTime': datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z'),
        'reason': 'TrafficShapingApplied',
        'message': 'Pod traffic shaping applied and journaled',
    }
    updated = [entry for entry in conditions if entry.get('type') != GATE]
    updated.append(new_condition)
    patch = [
        {'op': 'test', 'path': '/metadata/uid', 'value': uid},
        {'op': 'test', 'path': '/metadata/resourceVersion', 'value': meta['resourceVersion']},
        {'op': 'replace', 'path': '/status/conditions', 'value': updated},
    ]
    gate_journal['pods'][uid] = {'name': name, 'state': 'pending'}
    write_gate_journal(gate_path, gate_journal)
    kubectl(context, 'patch', 'pod', name, '--subresource=status', '--type=json',
            '-p', json.dumps(patch, separators=(',', ':')))
    gate_journal['pods'][uid]['state'] = 'complete'
    write_gate_journal(gate_path, gate_journal)
    print(f'admitted {NAMESPACE}/{name} uid={uid} node={node}', flush=True)


def run(args):
    if (not math.isfinite(args.duration) or not math.isfinite(args.interval)
            or args.duration <= 0 or args.interval <= 0):
        raise ValueError('duration and interval must be finite and positive')
    if args.shaping_journal.resolve() == args.gate_journal.resolve():
        raise ValueError('shaping and gate journals must be different files')
    # Keep both locks for the process lifetime, acquired in sorted order.
    locks = []
    try:
        for path in sorted((args.shaping_journal.resolve(), args.gate_journal.resolve())):
            path.parent.mkdir(parents=True, exist_ok=True)
            lock = open(str(path) + '.lock', 'a')
            locks.append(lock)
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        mobility_tc.kub = lambda argv: subprocess.check_output(
            ['kubectl', '--context', args.context, *argv], text=True, timeout=30)
        deployment = get_json(args.context, 'get', 'deployment', DEPLOYMENT)
        deployment_uid = deployment['metadata']['uid']
        if not has_gate(deployment.get('spec', {}).get('template', {}).get('spec', {})):
            raise RuntimeError(f'Deployment template lacks readiness gate {GATE}')
        if args.gate_journal.exists():
            gate_journal = json.loads(args.gate_journal.read_text())
            if (not isinstance(gate_journal, dict)
                    or gate_journal.get('context') != args.context
                    or gate_journal.get('namespace') != NAMESPACE
                    or gate_journal.get('deployment_uid') != deployment_uid
                    or not isinstance(gate_journal.get('pods'), dict)):
                raise RuntimeError('gate journal does not match this Deployment and context')
            if any(not isinstance(entry, dict) or entry.get('state') != 'complete'
                   for entry in gate_journal['pods'].values()):
                raise RuntimeError('gate journal contains an unknown prior outcome')
        else:
            gate_journal = {'context': args.context, 'namespace': NAMESPACE,
                            'deployment_uid': deployment_uid, 'pods': {}}
            write_gate_journal(args.gate_journal, gate_journal)
        # Reject incomplete shaping even for a currently absent pod: its outcome
        # may require cleanup and must not be overwritten by a later pod name.
        shaping = mobility_tc.read_journal(args.shaping_journal)
        if any(not isinstance(entry, dict) or entry.get('owned') is not True
               or not entry.get('uid') for entry in shaping['serving']):
            raise RuntimeError('shaping journal contains an unknown prior outcome')
        deadline = time.monotonic() + args.duration
        while time.monotonic() < deadline:
            deployment = get_json(args.context, 'get', 'deployment', DEPLOYMENT)
            if (deployment['metadata']['uid'] != deployment_uid
                    or not has_gate(deployment.get('spec', {}).get('template', {}).get('spec', {}))):
                raise RuntimeError('Deployment identity or readiness gate changed')
            replicas = get_json(args.context, 'get', 'replicasets')['items']
            replica_uids = {rs['metadata']['uid'] for rs in replicas
                            if controller_uid(rs, 'Deployment') == deployment_uid}
            pods = get_json(args.context, 'get', 'pods')['items']
            for pod in pods:
                if controller_uid(pod, 'ReplicaSet') in replica_uids:
                    reconcile_pod(args.context, pod, deployment_uid, replica_uids,
                                  args.shaping_journal, args.gate_journal, gate_journal)
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(min(args.interval, remaining))
    finally:
        for lock in reversed(locks):
            lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--context', required=True, help='explicit kubectl context')
    parser.add_argument('--shaping-journal', type=Path, required=True,
                        help='durable per-arm mobility_tc journal')
    parser.add_argument('--gate-journal', type=Path, required=True,
                        help='separate durable per-arm gate journal')
    parser.add_argument('--duration', type=float, required=True, help='watch duration in seconds')
    parser.add_argument('--interval', type=float, default=1.0, help='poll interval in seconds')
    args = parser.parse_args()
    try:
        run(args)
    except (Exception, KeyboardInterrupt) as exc:
        print(f'mobility gate stopped: {exc}', file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
