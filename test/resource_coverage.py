"""Phase-scoped, read-only resource evidence and conservative coverage checks."""
import asyncio
import json
import math
import os
import time

try:
    from scripts import load_host_resources, overnight_observe
except ModuleNotFoundError:
    from test.scripts import load_host_resources, overnight_observe

NODE_METRICS = (
    'cpu_cores_used', 'cpu_cores_total', 'ram_gb_used', 'ram_gb_total',
    'cuda_cores_used', 'cuda_cores_total', 'vram_gb_used', 'vram_gb_total',
    'node_disk_read_bytes', 'node_disk_written_bytes', 'node_filesystem_size_bytes',
    'node_filesystem_available_bytes', 'network_receive_bytes', 'network_transmit_bytes',
)
HOST_METRICS = ('cpu_ticks', 'memory_kib', 'disk_sectors', 'network_counters', 'filesystem_bytes')


def _series(metrics, key, **labels):
    for series in metrics.get(key, []):
        metric = series.get('metric', {})
        if not all(metric.get(k) == v for k, v in labels.items()):
            continue
        try:
            if math.isfinite(float(series['value'][1])):
                return True
        except (KeyError, IndexError, TypeError, ValueError):
            pass
    return False


def sample_issues(host, observer):
    """Require generator and serving-node resource coverage, not detailed attribution."""
    issues = []
    for key in HOST_METRICS:
        if not host.get('metrics', {}).get(key) or key in host.get('errors', {}):
            issues.append('generator missing ' + key)
    issues.extend('generator ' + key + ': ' + str(value) for key, value in host.get('errors', {}).items())
    metrics = observer.get('metrics', {})
    pods = observer.get('pods', [])
    if observer.get('errors', {}).get('pods') or not pods:
        issues.append('serving pod inventory unavailable or empty')
    active_pods = [p for p in pods if not p.get('deleting') and p.get('phase') != 'Pending']
    for pod in (active_pods or pods):
        name, namespace, node = pod.get('name'), pod.get('namespace'), pod.get('node')
        if not name or not namespace or not node or not pod.get('uid'):
            issues.append('serving pod identity or node missing')
            continue
        for key in NODE_METRICS:
            if not _series(metrics, key, node=node):
                issues.append(f'node {node} missing {key}')
        # Pod-level cAdvisor and PVC series are useful diagnostics but are not
        # required to establish node-level resource coverage.
    if observer.get('counter_decreases'):
        issues.append('observer counter decrease or reset')
    return sorted(set(issues))


class ResourceCollector:
    def __init__(self, path, prom_url, phase, interval=5.0, kubectl_host=None,
                 inventory_file=None, inventory_id=None):
        self.path, self.prom_url, self.phase, self.interval = path, prom_url, phase, interval
        self.kubectl_host = kubectl_host
        self.inventory_file, self.inventory_id = inventory_file, inventory_id
        self.previous = {}
        self.host_previous = {}
        self.records = []

    def sample(self, boundary):
        host = load_host_resources.sample()
        observer, self.previous = overnight_observe.sample(
            self.prom_url, time.time() + 60, interval=self.interval, previous=self.previous,
            query_keys=NODE_METRICS, kubectl_host=self.kubectl_host,
            inventory_file=self.inventory_file, inventory_id=self.inventory_id)
        current = load_host_resources.counters(host)
        decreases = [key for key, value in current.items()
                     if key in self.host_previous and value < self.host_previous[key]]
        self.host_previous = current
        issues = sample_issues(host, observer)
        if decreases:
            issues.append('generator counter decrease or reset: ' + ', '.join(decreases))
        record = {'phase': self.phase, 'boundary': boundary, 'host': host,
                  'observer': observer, 'issues': issues}
        with self.path.open('a', encoding='utf-8') as output:
            output.write(json.dumps(record, allow_nan=False) + '\n')
            output.flush()
            os.fsync(output.fileno())
        self.records.append(record)
        return issues

    async def periodic(self, stop):
        while True:
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.interval)
                return
            except asyncio.TimeoutError:
                if await asyncio.to_thread(self.sample, 'periodic'):
                    return

    def gate(self):
        issues = [issue for record in self.records for issue in record['issues']]
        boundaries = [record['boundary'] for record in self.records]
        if not boundaries or boundaries[0] != 'phase_start' or boundaries[-1] != 'phase_drained' or 'generation_end' not in boundaries:
            issues.append('missing phase boundary sample')
        for before, after in zip(self.records, self.records[1:]):
            if after['host']['timestamp'] - before['host']['timestamp'] > 3 * self.interval:
                issues.append('resource sampling gap exceeds three intervals')
        return {'ready': not issues, 'issues': sorted(set(issues)), 'samples': len(self.records),
                'sample_interval_seconds': self.interval, 'artifact': str(self.path)}
