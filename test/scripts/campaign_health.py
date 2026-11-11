#!/usr/bin/env python3
"""Read-only, host-local arm health monitor.

The worker state is the local overnight_remote.py worker.json, already in the
running state when monitoring begins. Output is JSON Lines on stdout. A final
completed event and exit 0 require a successful worker completion before the
absolute Unix --deadline; any fault, unavailable required observation, or
expired deadline emits a failed event and exits 1. The monitor does not stop the
worker, perform rollback, start workloads, or mutate Kubernetes.

KEDA mode requires exactly one ScaledObject and its controller-owned HPA targeting
the Deployment; Python mode requires neither. Their identities and configurations
are pinned on the first observation. Read permission is required for Deployment,
ReplicaSets, Pods, ScaledObjects, HPAs, and (where available) pod logs. Detection
is sampled, not continuous. Current-container logs since monitor start are scanned
on a best-effort basis, so a crash outside the retained log window or in an
unavailable log can be missed. Restart counts are checked independently.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time


ENGINE_CRASH = re.compile(
    r'(?im)^.*(?:EngineDeadError|_update_from_kv_xfer_finished|'
    r'EngineCore.*(?:crash|died|dead|fatal|fail|exception|exited)|'
    r'(?:crash|died|dead|fatal|fail|exception).*EngineCore).*$'
)


def emit(event: str, **fields: object) -> None:
    print(json.dumps({'event': event, 'timestamp': time.time(), **fields}, sort_keys=True), flush=True)


def identity_alive(identity: object) -> bool:
    if (not isinstance(identity, dict) or set(identity) != {'pid', 'start_ticks', 'boot_id'}
            or type(identity['pid']) is not int or identity['pid'] <= 0
            or type(identity['start_ticks']) is not int or identity['start_ticks'] <= 0
            or not isinstance(identity['boot_id'], str) or not identity['boot_id']):
        raise ValueError('invalid worker process identity')
    try:
        stat = Path(f"/proc/{identity['pid']}/stat").read_text()
        fields = stat[stat.rfind(')') + 2:].split()
        return (fields[0] not in ('Z', 'X', 'x') and int(fields[19]) == identity['start_ticks']
                and Path('/proc/sys/kernel/random/boot_id').read_text().strip() == identity['boot_id'])
    except FileNotFoundError:
        return False


def controller_uid(obj: dict) -> str | None:
    refs = obj.get('metadata', {}).get('ownerReferences', [])
    owners = [ref.get('uid') for ref in refs if ref.get('controller') is True]
    if len(owners) > 1:
        raise RuntimeError('object has multiple controller owners')
    return owners[0] if owners else None


def target_deployment(obj: dict, deployment: str, scaled: bool) -> bool:
    ref = obj.get('spec', {}).get('scaleTargetRef', {})
    kind = ref.get('kind', 'Deployment' if scaled else None)
    return ref.get('name') == deployment and kind == 'Deployment'


def object_signature(obj: dict) -> dict:
    metadata = obj['metadata']
    if not metadata.get('uid') or not metadata.get('name'):
        raise RuntimeError('autoscaler lacks identity')
    annotations = {k: v for k, v in metadata.get('annotations', {}).items()
                   if k != 'kubectl.kubernetes.io/last-applied-configuration'}
    return {'uid': metadata['uid'], 'name': metadata['name'],
            'ownerReferences': metadata.get('ownerReferences', []),
            'annotations': annotations,
            'labels': metadata.get('labels', {}), 'spec': obj['spec']}


def describe_ownership_diff(old: dict, new: dict) -> list[str]:
    diffs = []
    old_sos = {o['uid']: o for o in old.get('scaledobjects', [])}
    new_sos = {o['uid']: o for o in new.get('scaledobjects', [])}
    for uid in new_sos.keys() - old_sos.keys():
        diffs.append(f"unexpected ScaledObject added: {new_sos[uid]['name']} (uid={uid})")
    for uid in old_sos.keys() - new_sos.keys():
        diffs.append(f"expected ScaledObject removed: {old_sos[uid]['name']} (uid={uid})")
    for uid in old_sos.keys() & new_sos.keys():
        so_old, so_new = old_sos[uid], new_sos[uid]
        if so_old['name'] != so_new['name']:
            diffs.append(f"ScaledObject {uid} name changed: {so_old['name']} -> {so_new['name']}")
        if so_old['spec'] != so_new['spec']:
            diffs.append(f"ScaledObject '{so_new['name']}' spec changed: expected {json.dumps(so_old['spec'], sort_keys=True)}, got {json.dumps(so_new['spec'], sort_keys=True)}")
        if so_old['labels'] != so_new['labels']:
            diffs.append(f"ScaledObject '{so_new['name']}' labels changed: expected {so_old['labels']}, got {so_new['labels']}")
        if so_old['annotations'] != so_new['annotations']:
            diffs.append(f"ScaledObject '{so_new['name']}' annotations changed: expected {so_old['annotations']}, got {so_new['annotations']}")
        if so_old['ownerReferences'] != so_new['ownerReferences']:
            diffs.append(f"ScaledObject '{so_new['name']}' ownerReferences changed: expected {so_old['ownerReferences']}, got {so_new['ownerReferences']}")

    old_hpas = {o['uid']: o for o in old.get('hpas', [])}
    new_hpas = {o['uid']: o for o in new.get('hpas', [])}
    for uid in new_hpas.keys() - old_hpas.keys():
        diffs.append(f"unexpected HPA added: {new_hpas[uid]['name']} (uid={uid})")
    for uid in old_hpas.keys() - new_hpas.keys():
        diffs.append(f"expected HPA removed: {old_hpas[uid]['name']} (uid={uid})")
    for uid in old_hpas.keys() & new_hpas.keys():
        hpa_old, hpa_new = old_hpas[uid], new_hpas[uid]
        if hpa_old['name'] != hpa_new['name']:
            diffs.append(f"HPA {uid} name changed: {hpa_old['name']} -> {hpa_new['name']}")
        if hpa_old['spec'] != hpa_new['spec']:
            diffs.append(f"HPA '{hpa_new['name']}' spec changed: expected {json.dumps(hpa_old['spec'], sort_keys=True)}, got {json.dumps(hpa_new['spec'], sort_keys=True)}")
        if hpa_old['labels'] != hpa_new['labels']:
            diffs.append(f"HPA '{hpa_new['name']}' labels changed: expected {hpa_old['labels']}, got {hpa_new['labels']}")
        if hpa_old['annotations'] != hpa_new['annotations']:
            diffs.append(f"HPA '{hpa_new['name']}' annotations changed: expected {hpa_old['annotations']}, got {hpa_new['annotations']}")
        if hpa_old['ownerReferences'] != hpa_new['ownerReferences']:
            diffs.append(f"HPA '{hpa_new['name']}' ownerReferences changed: expected {hpa_old['ownerReferences']}, got {hpa_new['ownerReferences']}")

    if old.get('deployment_owners') != new.get('deployment_owners'):
        diffs.append(f"Deployment ownerReferences changed: expected {old.get('deployment_owners')}, got {new.get('deployment_owners')}")
    if old.get('deployment_keda_labels') != new.get('deployment_keda_labels'):
        diffs.append(f"Deployment KEDA labels changed: expected {old.get('deployment_keda_labels')}, got {new.get('deployment_keda_labels')}")
    if old.get('deployment_keda_annotations') != new.get('deployment_keda_annotations'):
        diffs.append(f"Deployment KEDA annotations changed: expected {old.get('deployment_keda_annotations')}, got {new.get('deployment_keda_annotations')}")

    if not diffs and old != new:
        diffs.append(f"unclassified ownership difference: expected {json.dumps(old, sort_keys=True)}, got {json.dumps(new, sort_keys=True)}")
    return diffs


class Monitor:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.end = time.monotonic() + max(0, args.deadline - time.time())
        self.since = datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')
        self.worker = None
        self.deployment_uid = None
        self.ownership = None
        self.restarts: dict[tuple[str, str], int] = {}
        self.initial_observation = True
        self.zero_since = None
        self.child_dead_since = None

    def remaining(self) -> float:
        left = min(self.args.deadline - time.time(), self.end - time.monotonic())
        if left <= 0:
            raise TimeoutError('monitor deadline expired')
        return left

    def kubectl(self, *args: str, optional: bool = False) -> str | None:
        timeout = min(self.args.request_timeout, self.remaining())
        command = ['kubectl', '--context', self.args.context, '--request-timeout', f'{timeout:.3f}s',
                   '-n', self.args.namespace, *args]
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        except (subprocess.TimeoutExpired, OSError) as exc:
            if optional:
                return None
            raise RuntimeError(f'kubectl observation failed: {exc}') from exc
        if result.returncode:
            if optional:
                return None
            raise RuntimeError(f'kubectl observation failed: {result.stderr[-2000:]}')
        self.remaining()
        return result.stdout

    def get(self, resource: str) -> dict:
        value = json.loads(self.kubectl('get', resource, '-o', 'json'))
        if not isinstance(value, dict):
            raise RuntimeError(f'invalid {resource} response')
        return value

    def items(self, resource: str) -> list:
        items = self.get(resource).get('items')
        if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
            raise RuntimeError(f'invalid {resource} list')
        return items

    def check_worker(self) -> bool:
        state = json.loads(self.args.worker_state.read_text())
        if not isinstance(state, dict):
            raise RuntimeError('invalid worker state')
        if state.get('condition') != self.args.condition or state.get('role') != self.args.role:
            raise RuntimeError('worker state does not match arm and role')
        identities = (state.get('identity'), state.get('child_identity'))
        if self.worker is None:
            if state.get('state') != 'running':
                raise RuntimeError('worker must be running before monitoring begins')
            self.worker = identities
        elif identities != self.worker:
            raise RuntimeError('worker identity changed')
        if state.get('state') == 'completed':
            if type(state.get('returncode')) is not int or state['returncode'] != 0:
                raise RuntimeError('worker completed unsuccessfully')
            return True
        if state.get('state') != 'running':
            raise RuntimeError(f"worker state is {state.get('state')!r}")
        if not identity_alive(identities[0]):
            raise RuntimeError('owned worker died')
        if identity_alive(identities[1]):
            self.child_dead_since = None
        else:
            # The worker can need one heartbeat interval to record the child's
            # exit. Allow that transition, but never hide a persistently dead child.
            now = time.monotonic()
            if self.child_dead_since is None:
                self.child_dead_since = now
            elif now - self.child_dead_since >= max(5.0, 2 * self.args.interval):
                raise RuntimeError('owned child died without a terminal worker record')
        return False

    def observe(self) -> None:
        deployment = self.get(f'deployment/{self.args.deployment}')
        meta = deployment.get('metadata', {})
        uid = meta.get('uid')
        if not uid or meta.get('name') != self.args.deployment:
            raise RuntimeError('invalid Deployment identity')
        if self.deployment_uid is None:
            self.deployment_uid = uid
        elif uid != self.deployment_uid:
            raise RuntimeError('Deployment identity changed')
        spec = deployment.get('spec', {})
        if self.args.container not in [c.get('name') for c in spec.get('template', {}).get('spec', {}).get('containers', [])]:
            raise RuntimeError('serving container not present in Deployment')

        scaled = [o for o in self.items('scaledobjects.keda.sh')
                  if target_deployment(o, self.args.deployment, True)]
        hpas = [o for o in self.items('horizontalpodautoscalers.autoscaling')
                if target_deployment(o, self.args.deployment, False)]
        if self.args.owner == 'python':
            if scaled or hpas:
                so_desc = [f"{o.get('metadata', {}).get('name')}(uid={o.get('metadata', {}).get('uid')})" for o in scaled]
                hpa_desc = [f"{o.get('metadata', {}).get('name')}(uid={o.get('metadata', {}).get('uid')})" for o in hpas]
                raise RuntimeError(f'Python ownership violated: active ScaledObjects={so_desc}, HPAs={hpa_desc}; foreign autoscaler active or cleanup incomplete')
        elif (len(scaled) != 1 or len(hpas) != 1 or
              controller_uid(hpas[0]) != scaled[0].get('metadata', {}).get('uid')):
            so_desc = [f"{o.get('metadata', {}).get('name')}(uid={o.get('metadata', {}).get('uid')})" for o in scaled]
            hpa_desc = [f"{o.get('metadata', {}).get('name')}(uid={o.get('metadata', {}).get('uid')})" for o in hpas]
            if len(scaled) != 1 or len(hpas) != 1:
                raise RuntimeError(f'KEDA ownership requires exactly one ScaledObject and one HPA, found ScaledObjects={so_desc}, HPAs={hpa_desc}; foreign autoscaler active or cleanup incomplete')
            raise RuntimeError(f"KEDA ownership requires HPA to be controller-owned by ScaledObject: HPA owner={controller_uid(hpas[0])}, ScaledObject uid={scaled[0].get('metadata', {}).get('uid')}")
        ownership = {'scaledobjects': sorted((object_signature(o) for o in scaled), key=lambda o: o['uid']),
                     'hpas': sorted((object_signature(o) for o in hpas), key=lambda o: o['uid']),
                     'deployment_owners': meta.get('ownerReferences', []),
                     'deployment_keda_labels': {k: v for k, v in meta.get('labels', {}).items() if 'keda' in k.lower()},
                     'deployment_keda_annotations': {k: v for k, v in meta.get('annotations', {}).items() if 'keda' in k.lower()}}
        if self.ownership is None:
            self.ownership = ownership
        elif ownership != self.ownership:
            diffs = describe_ownership_diff(self.ownership, ownership)
            diff_msg = '; '.join(diffs) if diffs else 'unspecified change'
            emit('ownership_drift', diffs=diffs, expected=self.ownership, actual=ownership)
            raise RuntimeError(f'autoscaler ownership or configuration changed: {diff_msg}')

        replicasets = self.items('replicasets.apps')
        rs_uids = {rs.get('metadata', {}).get('uid') for rs in replicasets if controller_uid(rs) == uid}
        rs_uids.discard(None)
        pods = [p for p in self.items('pods') if controller_uid(p) in rs_uids]
        logs_available = 0
        ready_pods = 0
        for pod in pods:
            pm = pod.get('metadata', {})
            pod_uid, name = pm.get('uid'), pm.get('name')
            if not pod_uid or not name:
                raise RuntimeError('serving pod lacks identity')
            statuses = pod.get('status', {}).get('containerStatuses', [])
            conditions = pod.get('status', {}).get('conditions', [])
            if (not pm.get('deletionTimestamp')
                    and any(c.get('type') == 'Ready' and c.get('status') == 'True' for c in conditions)
                    and any(s.get('name') == self.args.container and s.get('ready') is True for s in statuses)):
                ready_pods += 1
            for status in statuses:
                if status.get('name') != self.args.container:
                    continue
                count = status.get('restartCount')
                if type(count) is not int or count < 0:
                    raise RuntimeError('invalid serving container restart count')
                key = (pod_uid, self.args.container)
                previous = self.restarts.get(key, count if self.initial_observation else 0)
                if count > previous:
                    raise RuntimeError(f'serving container restart increased in pod {name}')
                self.restarts[key] = count
                if 'running' in status.get('state', {}):
                    logs = self.kubectl('logs', name, '-c', self.args.container, '--since-time', self.since,
                                        '--tail=2000', '--limit-bytes=1048576', optional=True)
                    if logs is not None:
                        logs_available += 1
                        if ENGINE_CRASH.search(logs):
                            raise RuntimeError(f'EngineCore crash reported in pod {name}')
        self.initial_observation = False
        ready = deployment.get('status', {}).get('readyReplicas', 0)
        desired = spec.get('replicas', 1)
        if type(ready) is not int or ready < 0 or type(desired) is not int or desired < 0:
            raise RuntimeError('invalid Deployment replica counts')
        ready = min(ready, ready_pods)
        if ready:
            self.zero_since = None
            readiness = 'ready'
        else:
            now = time.monotonic()
            if self.zero_since is None:
                self.zero_since = now
            if now - self.zero_since >= self.args.zero_grace:
                raise RuntimeError('zero ready replicas exceeded grace period')
            readiness = 'scale_up_pending' if desired > 0 else 'zero_desired'
        emit('observation', readiness=readiness, ready_replicas=ready, desired_replicas=desired,
             pods=len(pods), engine_logs_available=logs_available)

    def run(self) -> None:
        while True:
            self.remaining()
            if self.check_worker():
                emit('completed', condition=self.args.condition, role=self.args.role)
                return
            self.observe()
            time.sleep(min(self.args.interval, self.remaining()))


def positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError('must be finite and positive')
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--context', required=True, help='explicit kubectl context')
    parser.add_argument('--namespace', default='services')
    parser.add_argument('--deployment', default='vllm-edge-inference')
    parser.add_argument('--container', required=True, help='serving container name')
    parser.add_argument('--owner', choices=('python', 'keda'), required=True)
    parser.add_argument('--worker-state', type=Path, required=True, help='local running worker.json')
    parser.add_argument('--condition', required=True, help='arm/condition in worker.json')
    parser.add_argument('--role', required=True, help='role in worker.json')
    parser.add_argument('--deadline', type=positive_float, required=True, help='absolute Unix timestamp')
    parser.add_argument('--zero-grace', type=positive_float, default=180, help='continuous zero-ready grace in seconds')
    parser.add_argument('--interval', type=positive_float, default=5, help='sampling interval in seconds')
    parser.add_argument('--request-timeout', type=positive_float, default=10, help='per-kubectl timeout in seconds')
    args = parser.parse_args()
    try:
        if any(not value.strip() for value in (args.context, args.namespace, args.deployment, args.container, args.condition, args.role)):
            raise ValueError('context, resource names, condition, and role must not be empty')
        Monitor(args).run()
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        emit('failed', reason=str(exc) or type(exc).__name__, condition=args.condition, role=args.role)
        return 1


if __name__ == '__main__':
    sys.exit(main())
