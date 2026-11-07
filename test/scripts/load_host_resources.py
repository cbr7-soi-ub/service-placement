#!/usr/bin/env python3
"""Read-only Linux load-generator host sampler; raw counters are not rates."""
import argparse
import json
import math
import os
from pathlib import Path
import socket
import time


def sample(proc=Path('/proc'), mounts=('/',)):
    result = {'timestamp': time.time(), 'host': socket.gethostname(),
              'source': 'Linux /proc and statvfs', 'scope': 'host', 'metrics': {}, 'errors': {}}
    metrics = result['metrics']
    for name, filename in [('cpu_ticks', 'stat'), ('memory_kib', 'meminfo'),
                           ('disk_sectors', 'diskstats'), ('network_counters', 'net/dev')]:
        try:
            lines = (proc / filename).read_text().splitlines()
            if name == 'cpu_ticks':
                metrics[name] = {p[0]: [int(v) for v in p[1:]] for line in lines
                                 if (p := line.split()) and p[0].startswith('cpu')}
            elif name == 'memory_kib':
                metrics[name] = {p[0].rstrip(':'): int(p[1]) for line in lines
                                 if len(p := line.split()) >= 2 and p[1].isdigit()}
            elif name == 'disk_sectors':
                # Linux diskstats sectors are 512-byte units, irrespective of sector size.
                metrics[name] = {p[2]: {'read': int(p[5]), 'written': int(p[9])}
                                 for line in lines if len(p := line.split()) >= 14}
            else:
                metrics[name] = {}
                for line in lines[2:]:
                    iface, values = line.split(':', 1)
                    v = [int(x) for x in values.split()]
                    metrics[name][iface.strip()] = dict(zip(
                        ('rx_bytes', 'rx_packets', 'rx_errors', 'rx_drops', 'tx_bytes',
                         'tx_packets', 'tx_errors', 'tx_drops'),
                        (v[0], v[1], v[2], v[3], v[8], v[9], v[10], v[11])))
            if not metrics[name]:
                raise ValueError('no series')
        except (OSError, ValueError, IndexError) as exc:
            metrics.pop(name, None)
            result['errors'][name] = str(exc)
    metrics['filesystem_bytes'] = {}
    for mount in mounts:
        try:
            fs = os.statvfs(mount)
            metrics['filesystem_bytes'][mount] = {'capacity': fs.f_blocks * fs.f_frsize,
                                                    'available': fs.f_bavail * fs.f_frsize}
        except OSError as exc:
            result['errors']['filesystem:' + mount] = str(exc)
    result['clock_ticks_per_second'] = os.sysconf('SC_CLK_TCK')
    result['collection_finished'] = time.time()
    return result


def counters(record):
    result = {}
    def walk(prefix, value):
        if isinstance(value, dict):
            for key, child in value.items():
                walk(prefix + (key,), child)
        elif isinstance(value, list):
            for i, child in enumerate(value):
                walk(prefix + (str(i),), child)
        elif isinstance(value, (int, float)) and math.isfinite(value):
            result['/'.join(prefix)] = value
    for name in ('cpu_ticks', 'disk_sectors', 'network_counters'):
        walk((name,), record['metrics'].get(name, {}))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--deadline', type=float, required=True, help='absolute Unix time')
    parser.add_argument('--interval', type=float, default=5)
    parser.add_argument('--mount', action='append', dest='mounts', help='filesystem path; repeat for each relevant mount')
    args = parser.parse_args()
    if not math.isfinite(args.deadline) or not math.isfinite(args.interval) or args.interval <= 0:
        parser.error('finite deadline and positive finite interval required')
    previous = {}
    with args.output.open('x', encoding='utf-8', buffering=1) as output:
        while time.time() < args.deadline:
            started = time.time()
            record = sample(mounts=args.mounts or ['/'])
            record['sample_interval_seconds'] = args.interval
            current = counters(record)
            record['counter_decreases'] = [{'series': key, 'previous': previous[key], 'current': value}
                                           for key, value in current.items()
                                           if key in previous and value < previous[key]]
            previous = current
            output.write(json.dumps(record) + '\n')
            output.flush()
            os.fsync(output.fileno())
            time.sleep(max(0, min(args.interval - (time.time() - started), args.deadline - time.time())))


if __name__ == '__main__':
    main()
