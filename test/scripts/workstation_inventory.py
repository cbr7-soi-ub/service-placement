#!/usr/bin/env python3
"""Publish bounded, read-only core pod snapshots to a new private NUC directory."""
import argparse
import json
import math
import posixpath
import shlex
import subprocess
import time


SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
       '-o', 'StrictHostKeyChecking=yes']
KUBECTL = ['kubectl', '-n', 'services', 'get', 'pods', '-l',
           'app=vllm-edge-inference', '-o', 'json']
# The directory was created exclusively by this process. A unique temporary
# file prevents readers from observing a partial snapshot.
PUBLISH = '''import os, sys, tempfile
p = sys.argv[1]
fd, tmp = tempfile.mkstemp(prefix='.inventory-', dir=p)
try:
    with os.fdopen(fd, 'wb') as f:
        f.write(sys.stdin.buffer.read())
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, os.path.join(p, 'inventory.json'))
finally:
    if os.path.exists(tmp):
        os.unlink(tmp)
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--core', required=True, help='Workstation SSH destination for core kubectl')
    parser.add_argument('--nuc', required=True, help='Workstation SSH destination for the client host')
    parser.add_argument('--directory', required=True, help='New absolute private directory on the client host')
    parser.add_argument('--id', required=True, help='Unique 32-character lowercase hexadecimal identity')
    parser.add_argument('--deadline', required=True, type=float, help='Unix time at which publishing stops')
    parser.add_argument('--interval', type=float, default=5)
    args = parser.parse_args()
    if any(not host or host.startswith('-') for host in (args.core, args.nuc)):
        parser.error('invalid SSH destination')
    if not posixpath.isabs(args.directory) or posixpath.normpath(args.directory) != args.directory or args.directory == '/':
        parser.error('directory must be a normalized absolute path other than /')
    if len(args.id) != 32 or any(c not in '0123456789abcdef' for c in args.id):
        parser.error('id must be 32 lowercase hexadecimal characters')
    if (not math.isfinite(args.deadline) or args.deadline <= time.time()
            or not math.isfinite(args.interval) or not 0 < args.interval <= 10):
        parser.error('deadline must be future and interval must be in (0, 10] seconds')

    def ssh(host, command, **kwargs):
        remaining = args.deadline - time.time()
        if remaining <= 0:
            raise TimeoutError('inventory publisher deadline reached')
        return subprocess.run(SSH + [host, shlex.join(command)], check=True,
                              timeout=min(10, remaining), **kwargs)

    # Never reuse an existing directory or overwrite another run's results.
    ssh(args.nuc, ['mkdir', '-m', '700', '--', args.directory])
    print(f'Publishing {args.directory}/inventory.json id={args.id}', flush=True)
    while time.time() < args.deadline:
        captured_at = time.time()  # Before the core query, not after transport.
        result = ssh(args.core, KUBECTL, capture_output=True, text=True)
        inventory = json.loads(result.stdout)
        if not isinstance(inventory.get('items'), list):
            raise ValueError('core kubectl returned invalid pod inventory')
        snapshot = json.dumps({'schema': 'workstation-pod-inventory-v1', 'id': args.id,
                               'captured_at': captured_at, 'core': args.core,
                               'inventory': inventory}, allow_nan=False).encode()
        ssh(args.nuc, ['python3', '-c', PUBLISH, args.directory], input=snapshot)
        print(f'Published snapshot captured at {captured_at:.3f}', flush=True)
        time.sleep(max(0, min(args.interval - (time.time() - captured_at),
                              args.deadline - time.time())))


if __name__ == '__main__':
    main()
