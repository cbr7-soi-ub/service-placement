#!/usr/bin/env python3
"""Symmetric 20ms traffic control for mobility experiments.

Applies 20ms delay each direction on cross-node inference traffic:
1. UPF egress to remote pod subnets: 20ms delay on port 8000.
2. Serving pod egress to remote UPF IPs: 20ms delay from port 8000.
Same-node traffic bypasses delay (0ms) in both directions.
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

HANDLE = '7a10:'

UPF_IPS = {
    'gnb-2': '172.16.20.70',
    'gnb-3': '172.16.20.200',
}

NODE_SUBNETS = {
    'core-5g': ['172.16.10.0/24'],
    'gnb-2': ['172.16.20.64/26'],
    'gnb-3': ['172.16.20.192/26'],
}

def kub(args):
    return subprocess.check_output(['kubectl', *args], text=True, timeout=30)

def tc(target, *args):
    uid = target.get('uid')
    if uid:
        pod = json.loads(kub(['-n', target['namespace'], 'get', 'pod', target['pod'], '-o', 'json']))
        if pod.get('metadata', {}).get('uid') != uid:
            raise RuntimeError(f"Pod identity changed for {target['namespace']}/{target['pod']}")
    return kub(['-n', target['namespace'], 'exec', target['pod'], '-c', target['container'], '--', 'tc', *args])

def read_journal(path: Path) -> dict:
    if not path.exists():
        return {'upfs': [], 'serving': []}
    data = json.loads(path.read_text())
    if (not isinstance(data, dict) or set(data) != {'upfs', 'serving'}
            or any(not isinstance(data[key], list) for key in ('upfs', 'serving'))):
        raise ValueError(f"Invalid traffic shaping journal: {path}")
    return data

def bind_target(target):
    pod = json.loads(kub(['-n', target['namespace'], 'get', 'pod', target['pod'], '-o', 'json']))
    uid = pod.get('metadata', {}).get('uid')
    if not isinstance(uid, str) or not uid or pod.get('spec', {}).get('nodeName') != target['node']:
        raise RuntimeError(f"Could not verify pod identity and node: {target['pod']}")
    target['uid'] = uid
    return pod

def write_journal(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as stream:
        json.dump(data, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)

def apply_shaping(target, filters):
    """Apply prio qdisc + netem 20ms delay on parent 7a10:3 and attach flower filters."""
    current = json.loads(tc(target, '-j', 'qdisc', 'show', 'dev', 'eth0'))
    if len(current) != 1 or current[0].get('kind') != 'noqueue':
        raise RuntimeError(f"Refusing to replace existing qdisc on {target['pod']}: {current}")
    
    tc(target, 'qdisc', 'add', 'dev', 'eth0', 'root', 'handle', HANDLE, 'prio', 'bands', '3', 'priomap', *(['0']*16))
    tc(target, 'qdisc', 'add', 'dev', 'eth0', 'parent', '7a10:3', 'handle', '7a20:', 'netem', 'delay', '20ms', 'limit', '10000')

    pref = 1
    for f in filters:
        tc(target, 'filter', 'add', 'dev', 'eth0', 'protocol', 'ip', 'parent', HANDLE,
           'pref', str(pref), 'flower', *f, 'classid', '7a10:3')
        pref += 1

def remove_shaping(target):
    """Remove owned qdisc and verify restoration to noqueue."""
    current = json.loads(tc(target, '-j', 'qdisc', 'show', 'dev', 'eth0'))
    if any(q.get('handle') == HANDLE for q in current):
        tc(target, 'qdisc', 'del', 'dev', 'eth0', 'root', 'handle', HANDLE)
    after = json.loads(tc(target, '-j', 'qdisc', 'show', 'dev', 'eth0'))
    if len(after) != 1 or after[0]['kind'] != 'noqueue':
        raise RuntimeError(f"Failed restoring noqueue on {target['pod']}: {after}")

def apply_pod_shaping(pod_name: str, node_name: str, namespace: str = 'services', journal_path: Path | None = None):
    """Apply 20ms symmetric shaping to a specific serving pod on node_name."""
    target = {'namespace': namespace, 'pod': pod_name, 'container': 'vllm-serve', 'node': node_name, 'owned': False}
    bind_target(target)
    if journal_path:
        journal = read_journal(journal_path)
        if any(s.get('pod') == pod_name for s in journal.get('serving', [])):
            raise RuntimeError(f"Serving pod already appears in shaping journal: {pod_name}")
        existing = list(journal['serving'])
        existing.append(target)
        journal['serving'] = existing
        write_journal(journal_path, journal)

    filters = []
    for upf_node, upf_ip in UPF_IPS.items():
        if upf_node != node_name:
            filters.append(['dst_ip', upf_ip, 'ip_proto', 'tcp', 'src_port', '8000'])
    apply_shaping(target, filters)
    target['owned'] = True

    if journal_path:
        journal = read_journal(journal_path)
        for s in journal.get('serving', []):
            if s.get('pod') == pod_name:
                s['owned'] = True
        write_journal(journal_path, journal)

    return filters

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['apply', 'apply-pod', 'inspect', 'remove'])
    p.add_argument('--journal', type=Path, default=Path('/tmp/mobility_tc.json'))
    p.add_argument('--pod', help="Pod name for apply-pod")
    p.add_argument('--node', help="Node name for apply-pod")
    p.add_argument('--namespace', default='services', help="Namespace for apply-pod")
    a = p.parse_args()

    if a.action == 'apply-pod':
        if not a.pod or not a.node:
            raise ValueError("apply-pod requires --pod and --node")
        filters = apply_pod_shaping(a.pod, a.node, a.namespace, journal_path=a.journal)
        print(f"Applied 20ms egress shaping to pod '{a.pod}' on node '{a.node}' with filters: {filters}")
        return

    upf_targets = [
        {'namespace': 'open5gs', 'pod': 'upf-gnb-2-0', 'container': 'upf', 'node': 'gnb-2', 'owned': False},
        {'namespace': 'open5gs', 'pod': 'upf-gnb-3-0', 'container': 'upf', 'node': 'gnb-3', 'owned': False},
    ]

    if a.action == 'apply':
        if a.journal.exists():
            raise RuntimeError(f"Traffic shaping journal already exists: {a.journal}")
        for target in upf_targets:
            pod = bind_target(target)
            if pod.get('status', {}).get('podIP') != UPF_IPS[target['node']]:
                raise RuntimeError(f"UPF IP changed for {target['pod']}; refusing stale filters")
        journal_data = read_journal(a.journal)
        journal_data['upfs'] = upf_targets
        write_journal(a.journal, journal_data)

        for t in upf_targets:
            remote_subnets = []
            for node, subnets in NODE_SUBNETS.items():
                if node != t['node']:
                    remote_subnets.extend(subnets)
            t['remote_subnets'] = remote_subnets

            filters = []
            for subnet in remote_subnets:
                filters.append(['dst_ip', subnet, 'ip_proto', 'tcp', 'dst_port', '8000'])
            apply_shaping(t, filters)
            t['owned'] = True
            write_journal(a.journal, journal_data)

        write_journal(a.journal, journal_data)

        # Apply to currently active serving pod
        pods = json.loads(kub(['-n', 'services', 'get', 'pods', '-l', 'app=vllm-edge-inference', '-o', 'json']))['items']
        for p_obj in pods:
            p_name = p_obj['metadata']['name']
            p_node = p_obj['spec'].get('nodeName')
            meta = p_obj.get('metadata', {})
            status = p_obj.get('status', {})
            conditions = status.get('conditions', [])
            is_ready = any(c.get('type') == 'Ready' and c.get('status') == 'True' for c in conditions)
            is_terminating = (meta.get('deletionTimestamp') is not None) or (meta.get('deletion_timestamp') is not None)
            if p_node and status.get('phase') == 'Running' and is_ready and not is_terminating:
                apply_pod_shaping(p_name, p_node, journal_path=a.journal)

        journal_data = read_journal(a.journal)
        print("Applied symmetric 20ms mobility delay rules to UPFs and active serving pod:")
        print(json.dumps(journal_data, indent=2))

    elif a.action == 'inspect':
        for t in upf_targets:
            print(t['pod'], tc(t, '-s', '-j', 'qdisc', 'show', 'dev', 'eth0'))
        pods = json.loads(kub(['-n', 'services', 'get', 'pods', '-l', 'app=vllm-edge-inference', '-o', 'json']))['items']
        for p_obj in pods:
            p_name = p_obj['metadata']['name']
            t = {'namespace': 'services', 'pod': p_name, 'container': 'vllm-serve'}
            print(p_name, tc(t, '-s', '-j', 'qdisc', 'show', 'dev', 'eth0'))

    elif a.action == 'remove':
        if not a.journal.exists():
            raise RuntimeError(f"Traffic shaping journal not found: {a.journal}")
        journal_data = read_journal(a.journal)
        targets = journal_data['upfs'] + journal_data['serving']
        if not targets:
            raise RuntimeError("Traffic shaping journal has no owned targets")
        errors = []
        for target in targets:
            if not isinstance(target, dict) or not target.get('uid'):
                errors.append('journal target has no recorded pod UID')
                continue
            try:
                remove_shaping(target)
            except Exception as exc:
                errors.append(f"{target.get('pod', '<unknown>')}: {exc}")
        if errors:
            raise RuntimeError("Traffic shaping cleanup unverified; journal preserved: " + "; ".join(errors))
        a.journal.unlink()
        print("Verified journaled qdiscs removed and interfaces restored to noqueue.")

if __name__ == '__main__':
    main()
