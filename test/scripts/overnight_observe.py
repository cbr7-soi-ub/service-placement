#!/usr/bin/env python3
"""Read-only resource sampler; Kubernetes pod inventory may run on the core."""
import argparse
import json
import math
import shlex
import urllib.error
import os
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

QUERIES = {
    'cpu_cores_used': 'node:cpu_cores:used',
    'cpu_cores_total': 'node:cpu_cores:total',
    'ram_gb_used': 'node:memory_gb:used',
    'ram_gb_total': 'node:memory_gb:total',
    'cuda_cores_used': 'node:cuda_cores:used',
    'cuda_cores_total': 'node:cuda_cores:total',
    'vram_gb_used': 'node:vram_gb:used',
    'vram_gb_total': 'node:vram_gb:total',
    'gpu_util': 'DCGM_FI_DEV_GPU_UTIL',
    'power_w': 'DCGM_FI_DEV_POWER_USAGE',
    'running': 'vllm:num_requests_running',
    'waiting': 'vllm:num_requests_waiting',
    'kv_usage': 'vllm:kv_cache_usage_perc',
    'arrival': 'gnb:request_rate:lambda',
    'upf_arrival': 'upf:request_rate:lambda',
    'ttft_p90_s': 'histogram_quantile(0.9, sum by (le,node,pod) (rate(vllm:time_to_first_token_seconds_bucket[30s])))',
    'queue_p90_s': 'histogram_quantile(0.9, sum by (le,node,pod) (rate(vllm:request_queue_time_seconds_bucket[30s])))',
    'token_rate': 'sum by (node,pod) (rate(vllm:generation_tokens_total[30s]))',
    'itl_p90_s': 'histogram_quantile(0.9, sum by (le,node,pod) (rate(vllm:inter_token_latency_seconds_bucket[30s])))',
    'cpu_busy': '1 - avg by (node) (rate(node_cpu_seconds_total{mode="idle"}[30s]))',
    'memory_available_bytes': 'node_memory_MemAvailable_bytes',
    'memory_total_bytes': 'node_memory_MemTotal_bytes',
    'network_receive_bytes': 'node_network_receive_bytes_total{device!~"lo|cali.*|veth.*"}',
    'network_transmit_bytes': 'node_network_transmit_bytes_total{device!~"lo|cali.*|veth.*"}',
    'network_receive_drop': 'node_network_receive_drop_total{device!~"lo|cali.*|veth.*"}',
    'network_transmit_drop': 'node_network_transmit_drop_total{device!~"lo|cali.*|veth.*"}',
    'tcp_retransmits': 'node_netstat_Tcp_RetransSegs',
    # Raw counters are retained rather than deriving rates across resets or gaps.
    'node_cpu_seconds': 'node_cpu_seconds_total',
    'node_disk_read_bytes': 'node_disk_read_bytes_total',
    'node_disk_written_bytes': 'node_disk_written_bytes_total',
    'node_filesystem_size_bytes': 'node_filesystem_size_bytes',
    'node_filesystem_available_bytes': 'node_filesystem_avail_bytes',
    'node_network_receive_packets': 'node_network_receive_packets_total',
    'node_network_transmit_packets': 'node_network_transmit_packets_total',
    'gpu_memory_used_mib': 'DCGM_FI_DEV_FB_USED',
    'gpu_memory_free_mib': 'DCGM_FI_DEV_FB_FREE',
    'pod_cpu_seconds': 'container_cpu_usage_seconds_total{container!="",container!="POD"}',
    'pod_memory_working_set_bytes': 'container_memory_working_set_bytes{container!="",container!="POD"}',
    'pod_disk_read_bytes': 'container_fs_reads_bytes_total{container!="",container!="POD"}',
    'pod_disk_written_bytes': 'container_fs_writes_bytes_total{container!="",container!="POD"}',
    'pod_disk_capacity_bytes': 'container_fs_limit_bytes{container!="",container!="POD"}',
    'pod_disk_used_bytes': 'container_fs_usage_bytes{container!="",container!="POD"}',
    'pod_volume_capacity_bytes': 'kubelet_volume_stats_capacity_bytes',
    'pod_volume_used_bytes': 'kubelet_volume_stats_used_bytes',
    'pod_network_receive_bytes': 'container_network_receive_bytes_total',
    'pod_network_transmit_bytes': 'container_network_transmit_bytes_total',
    'pod_network_receive_packets': 'container_network_receive_packets_total',
    'pod_network_transmit_packets': 'container_network_transmit_packets_total',
    'pod_network_receive_drop': 'container_network_receive_packets_dropped_total',
    'pod_network_transmit_drop': 'container_network_transmit_packets_dropped_total',
    'pod_cpu_request_cores': 'kube_pod_container_resource_requests{resource="cpu"}',
    'pod_cpu_limit_cores': 'kube_pod_container_resource_limits{resource="cpu"}',
    'pod_memory_request_bytes': 'kube_pod_container_resource_requests{resource="memory"}',
    'pod_memory_limit_bytes': 'kube_pod_container_resource_limits{resource="memory"}',
    'pod_gpu_request': 'kube_pod_container_resource_requests{resource="nvidia_com_gpu"}',
    'pod_gpu_limit': 'kube_pod_container_resource_limits{resource="nvidia_com_gpu"}',
}


COUNTERS = {key for key in QUERIES if key in {
    'node_cpu_seconds', 'node_disk_read_bytes', 'node_disk_written_bytes',
    'network_receive_bytes', 'network_transmit_bytes', 'network_receive_drop',
    'network_transmit_drop', 'node_network_receive_packets', 'node_network_transmit_packets',
    'pod_cpu_seconds', 'pod_disk_read_bytes', 'pod_disk_written_bytes',
    'pod_network_receive_bytes', 'pod_network_transmit_bytes',
    'pod_network_receive_packets', 'pod_network_transmit_packets',
    'pod_network_receive_drop', 'pod_network_transmit_drop', 'tcp_retransmits'}}


def counter_discontinuities(metrics, previous):
    """Compare identical label sets only; gaps invalidate the previous observation."""
    current, decreases = {}, []
    for name in COUNTERS:
        for series in metrics.get(name, []):
            try:
                identity = (name, json.dumps(series['metric'], sort_keys=True))
                value = float(series['value'][1])
                if not math.isfinite(value):
                    continue
                current[identity] = value
                if identity in previous and value < previous[identity]:
                    decreases.append({'metric': name, 'labels': series['metric'],
                                      'previous': previous[identity], 'current': value})
            except (KeyError, TypeError, ValueError, IndexError):
                continue
    return current, decreases

def sample(prom_url, deadline, interval=5, previous=None, query_keys=None,
           kubectl_host=None, inventory_file=None, inventory_id=None):
    started = time.time()
    queries = QUERIES if query_keys is None else {key: QUERIES[key] for key in query_keys}
    record = {'timestamp': started, 'source': prom_url, 'queries': queries,
              'sample_interval_seconds': interval, 'metrics': {}, 'errors': {},
              'query_retries': {},
              'scope_note': 'Node, GPU device, container, and volume scopes are identified by Prometheus labels; GPU utilization is not pod-attributed.',
              'units_note': 'CPU counters are seconds; memory and disk/network byte series are bytes except GPU framebuffer MiB; GPU utilization is percent; network packet/drop series are packets.'}
    for key, query in queries.items():
        url = prom_url + '/api/v1/query?' + urllib.parse.urlencode({'query': query})
        for attempt in range(2):
            try:
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise TimeoutError('observer deadline reached')
                with urllib.request.urlopen(url, timeout=min(4, remaining)) as response:
                    result = json.load(response)
                if result.get('status') != 'success':
                    raise RuntimeError(result)
                record['metrics'][key] = result['data']['result']
                if not record['metrics'][key]:
                    record['errors'][key] = 'no series'
                break
            except urllib.error.HTTPError as exc:
                if attempt == 0 and 500 <= exc.code < 600 and deadline - time.time() > 0.25:
                    record['query_retries'][key] = 1
                    time.sleep(0.25)
                    continue
                record['errors'][key] = str(exc)
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt == 0 and deadline - time.time() > 0.25:
                    record['query_retries'][key] = 1
                    time.sleep(0.25)
                    continue
                record['errors'][key] = str(exc)
                break
            except Exception as exc:
                record['errors'][key] = str(exc)
                break
    try:
        remaining = deadline - time.time()
        if remaining <= 0:
            raise TimeoutError('observer deadline reached')
        kubectl = ['kubectl', '-n', 'services', 'get', 'pods',
                   '-l', 'app=vllm-edge-inference', '-o', 'json']
        if inventory_file is not None:
            if kubectl_host is not None:
                raise ValueError('inventory file and kubectl host are mutually exclusive')
            if not inventory_id or len(inventory_id) != 32 or any(c not in '0123456789abcdef' for c in inventory_id):
                raise ValueError('inventory identity must be 32 lowercase hexadecimal characters')
            with open(inventory_file, encoding='utf-8') as source:
                snapshot = json.load(source)
            if snapshot.get('schema') != 'workstation-pod-inventory-v1' or snapshot.get('id') != inventory_id:
                raise ValueError('inventory identity or schema mismatch')
            captured = snapshot.get('captured_at')
            now = time.time()
            if (isinstance(captured, bool) or not isinstance(captured, (int, float))
                    or not math.isfinite(captured) or captured > now + 2 or now - captured > 30):
                raise ValueError('inventory snapshot is stale or has a future timestamp')
            record['pod_inventory_source'] = f"workstation via {snapshot['core']} ({inventory_id})"
            inventory = snapshot['inventory']
        else:
            if inventory_id is not None:
                raise ValueError('inventory identity requires an inventory file')
            if kubectl_host is None:
                command = kubectl
            else:
                if not isinstance(kubectl_host, str) or not kubectl_host or kubectl_host.startswith('-'):
                    raise ValueError('invalid SSH destination for core-side pod inventory')
                command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
                           kubectl_host, shlex.join(kubectl)]
                sudo_user = os.environ.get('SUDO_USER')
                if os.geteuid() == 0 and sudo_user:
                    command = ['sudo', '-n', '-u', sudo_user, '--', *command]
            record['pod_inventory_source'] = (
                'local kubectl' if kubectl_host is None else
                f'ssh {kubectl_host} -> core kubectl')
            result = subprocess.run(command, capture_output=True, text=True,
                                    timeout=min(8, remaining), check=True)
            inventory = json.loads(result.stdout)
        record['pods'] = [
            {'name': pod['metadata']['name'], 'uid': pod['metadata'].get('uid'),
             'namespace': pod['metadata'].get('namespace'), 'node': pod['spec'].get('nodeName'),
             'containers': [{'name': c['name'], 'resources': c.get('resources', {})}
                            for c in pod['spec'].get('containers', [])],
             'persistent_volume_claims': [v['persistentVolumeClaim']['claimName']
                                          for v in pod.get('spec', {}).get('volumes', [])
                                          if v.get('persistentVolumeClaim', {}).get('claimName')],
             'ready': all(c.get('ready', False) for c in pod['status'].get('containerStatuses', [])) and bool(pod['status'].get('containerStatuses')),
             'deleting': bool(pod['metadata'].get('deletionTimestamp')),
             'phase': pod['status'].get('phase')}
            for pod in inventory['items']]
    except Exception as exc:
        record['errors']['pods'] = str(exc)
    current, record['counter_decreases'] = counter_discontinuities(record['metrics'], previous or {})
    record['collection_finished'] = time.time()
    return record, current

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--deadline', type=float, required=True)
    parser.add_argument('--prom-url', default='http://10.34.211.140:30990')
    parser.add_argument('--interval', type=float, default=5)
    parser.add_argument('--kubectl-host',
                        help='SSH destination where read-only Kubernetes pod inventory runs')
    parser.add_argument('--inventory-file', help='Workstation-published inventory JSON on this host')
    parser.add_argument('--inventory-id', help='Expected unique workstation inventory identity')
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval <= 0 or not math.isfinite(args.deadline):
        parser.error('--interval must be positive and interval/deadline finite')
    run = Path(args.run)
    previous = {}
    with (run / 'observer.jsonl').open('a', buffering=1) as output:
        while time.time() < args.deadline and not (run / 'restore.request').exists():
            record, previous = sample(args.prom_url, args.deadline, args.interval,
                                      previous, kubectl_host=args.kubectl_host,
                                      inventory_file=args.inventory_file, inventory_id=args.inventory_id)
            output.write(json.dumps(record) + '\n')
            print(json.dumps({'timestamp': record['timestamp'], 'ready': sum(p['ready'] and not p['deleting'] for p in record.get('pods', [])), 'errors': record['errors']}), flush=True)
            time.sleep(max(0, min(args.interval - (time.time() - record['timestamp']), args.deadline - time.time())))


if __name__ == '__main__':
    main()
