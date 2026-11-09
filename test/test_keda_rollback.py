"""Exercise KEDA handoff, replica adoption and rollback against local fixtures."""
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'controller'))
import keda_rollback
from kubernetes import config


class KedaRollbackTest(unittest.TestCase):
    def test_drained_keda_arm_restores_replica_drift_with_delete_preconditions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state_path = root / 'state.json'
            uid, scaler_uid = 'deployment-uid', 'scaler-uid'
            initial, current = {'replicas': 1}, {'replicas': 2}
            deployment = {'apiVersion': 'apps/v1', 'kind': 'Deployment', 'metadata': {
                'name': 'vllm-edge-inference', 'namespace': 'services', 'uid': uid,
                'resourceVersion': '12'}, 'spec': current}
            state_path.write_text(json.dumps({'keda': True, 'deployment': deployment, 'deletes': []}))

            class Handler(BaseHTTPRequestHandler):
                def do_DELETE(self):
                    body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                    state = json.loads(state_path.read_text())
                    state['deletes'].append(body)
                    if body.get('preconditions') != {'uid': scaler_uid, 'resourceVersion': '7'}:
                        self.send_response(409)
                    else:
                        state['keda'] = False
                        state_path.write_text(json.dumps(state))
                        self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(b'{"kind":"Status","status":"Success"}')

                def do_GET(self):
                    state = json.loads(state_path.read_text())
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(json.dumps(state['deployment']).encode())

                def log_message(self, *_args):
                    pass

            server = HTTPServer(('127.0.0.1', 0), Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(thread.join)
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
            kubeconfig = root / 'kubeconfig'
            kubeconfig.write_text(
                'apiVersion: v1\nkind: Config\nclusters:\n- name: test\n  cluster:\n'
                f'    server: http://127.0.0.1:{server.server_port}\n'
                'contexts:\n- name: test\n  context:\n    cluster: test\n    user: test\n'
                'current-context: test\nusers:\n- name: test\n  user: {}\n')
            binary = root / 'kubectl'
            binary.write_text('''#!/usr/bin/env python3
import json,sys
from pathlib import Path
p=Path(%r); s=json.loads(p.read_text()); a=sys.argv
if 'scaledobjects.keda.sh' in a:
 obj={'metadata':{'name':'vllm-edge-queue-baseline','uid':'scaler-uid','resourceVersion':'7'},'spec':{'scaleTargetRef':{'name':'vllm-edge-inference'}}}
 print(json.dumps({'items':[obj] if s['keda'] else []}))
elif 'horizontalpodautoscalers.autoscaling' in a:
 obj={'metadata':{'name':'keda-hpa-vllm-edge-queue-baseline','uid':'hpa-uid','resourceVersion':'8','ownerReferences':[{'uid':'scaler-uid','kind':'ScaledObject','apiVersion':'keda.sh/v1alpha1'}]},'spec':{'scaleTargetRef':{'name':'vllm-edge-inference','kind':'Deployment','apiVersion':'apps/v1'}}}
 print(json.dumps({'items':[obj] if s['keda'] else []}))
elif 'get' in a:
 print(json.dumps(s['deployment']))
elif 'patch' in a:
 patch=json.loads(a[a.index('-p')+1]); d=s['deployment']
 assert patch[0]['value']==d['metadata']['uid'] and patch[1]['value']==d['metadata']['resourceVersion'] and patch[2]['value']==d['spec']
 d['spec']=patch[3]['value']; s['deployment']=d; p.write_text(json.dumps(s)); print('{}')
elif 'rollout' in a: print('ok')
else: raise SystemExit(2)
''' % str(state_path))
            binary.chmod(0o700)
            snapshot = root / 'snapshot.json'
            original = dict(deployment, spec=initial)
            snapshot.write_text(json.dumps(original))
            capture = root / 'capture.json'
            capture.write_text(json.dumps({'context': 'test', 'uid': uid,
                'snapshot_sha256': hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                'snapshot_path': str(snapshot), 'pre_run_spec': initial}))
            journal = root / 'journal.json'
            journal.write_text(json.dumps({'version': 1, 'state': 'committed',
                'namespace': 'services', 'name': 'vllm-edge-inference', 'uid': uid,
                'resource_version': '10', 'initial_resource_version': '10',
                'initial_spec': initial, 'spec': initial}))
            Path(str(journal) + '.lock').touch()
            deadline = time.time() + 25
            snapshots = {}
            for role in ('client', 'controller'):
                identity = {'condition': 'fixture', 'role': role, 'deadline': deadline}
                snapshots[role] = {'worker': identity, 'monitor': {**identity,
                    'state': 'completed', 'drain': {'state': 'verified'}},
                    'worker_alive': False, 'child_alive': False, 'monitor_alive': False}
            coordinator = root / 'coordinator.json'
            coordinator.write_text(json.dumps({'state': 'completed', 'condition': 'fixture',
                'deadline': deadline, 'drain_verified': True, 'drain_snapshots': snapshots}))
            load = config.load_kube_config
            with patch.dict(os.environ, {'PATH': str(root) + os.pathsep + os.environ['PATH'],
                                         'KUBECONFIG': str(kubeconfig)}), \
                 patch.object(config, 'load_kube_config',
                              side_effect=lambda context, **kw: load(config_file=str(kubeconfig), context=context)):
                with self.assertRaisesRegex(RuntimeError, 'differs from the authorized'):
                    keda_rollback.execute(capture, hashlib.sha256(capture.read_bytes()).hexdigest(),
                        journal, coordinator, hashlib.sha256(coordinator.read_bytes()).hexdigest(),
                        time.time() + 20, root / 'wrong-result.json', 'different-uid')
                self.assertTrue(json.loads(state_path.read_text())['keda'])
                result = keda_rollback.execute(capture, hashlib.sha256(capture.read_bytes()).hexdigest(),
                    journal, coordinator, hashlib.sha256(coordinator.read_bytes()).hexdigest(),
                    time.time() + 20, root / 'result.json', scaler_uid)
            final = json.loads(state_path.read_text())
            self.assertEqual(result['state'], 'verified')
            self.assertFalse(final['keda'])
            self.assertEqual(final['deployment']['spec'], initial)
            self.assertEqual(final['deletes'], [{'preconditions': {'uid': scaler_uid, 'resourceVersion': '7'}}])
            self.assertEqual(json.loads((root / 'result.json.handoff.json').read_text())['state'], 'verified')


if __name__ == '__main__':
    unittest.main()
