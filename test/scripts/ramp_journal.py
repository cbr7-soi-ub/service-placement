#!/usr/bin/env python3
"""Initialize controller ownership only against a pinned approved Deployment capture.

Run on the controller/rollback host, with the same private durable journal path
that the controller will use. This command performs Kubernetes reads only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import ramp_supervisor as supervisor

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'controller'))
from config.settings import KubernetesSettings
from orchestrator.deployment_journal import initialize_deployment


def initialize(capture_path: Path, digest: str, journal_path: Path, apps=None) -> dict:
    if (len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest)
            or not capture_path.is_absolute() or not journal_path.is_absolute()):
        raise ValueError('absolute paths and a lowercase capture SHA-256 are required')
    raw = capture_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise RuntimeError('capture digest changed')
    capture = json.loads(raw)
    if (not isinstance(capture, dict)
            or set(capture) != {'context', 'uid', 'snapshot_sha256', 'snapshot_path', 'pre_run_spec'}
            or not isinstance(capture['context'], str) or not capture['context'].strip()
            or not isinstance(capture['uid'], str) or not capture['uid']
            or not isinstance(capture['snapshot_path'], str)
            or not Path(capture['snapshot_path']).is_absolute()
            or not isinstance(capture['pre_run_spec'], dict)):
        raise ValueError('invalid capture')
    snapshot_raw = Path(capture['snapshot_path']).read_bytes()
    if hashlib.sha256(snapshot_raw).hexdigest() != capture['snapshot_sha256']:
        raise RuntimeError('pinned snapshot changed')
    snapshot = json.loads(snapshot_raw)
    if (snapshot.get('kind') != 'Deployment'
            or snapshot.get('metadata', {}).get('name') != 'vllm-edge-inference'
            or snapshot.get('metadata', {}).get('namespace') != 'services'
            or snapshot.get('metadata', {}).get('uid') != capture['uid']
            or snapshot.get('spec') != capture['pre_run_spec']):
        raise RuntimeError('capture does not match pinned snapshot')
    if apps is None:
        from kubernetes import client, config
        config.load_kube_config(config_file=KubernetesSettings().kubeconfig_path,
                                context=capture['context'])
        apps = client.AppsV1Api()
    record = initialize_deployment(apps, str(journal_path), 'services', 'vllm-edge-inference')
    if (record.get('uid') != capture['uid']
            or record.get('initial_spec') != capture['pre_run_spec']):
        raise RuntimeError('initialized journal does not match pinned capture; preserve it and do not launch')
    return {'state': 'initialized', 'capture_sha256': digest, 'journal': str(journal_path),
            'context': capture['context'], 'uid': capture['uid']}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--capture-sha256', required=True)
    parser.add_argument('--journal', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(initialize(args.capture, args.capture_sha256, args.journal)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
